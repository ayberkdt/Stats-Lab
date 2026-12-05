"""Tests for indexed block streams and the deterministic block executor."""

from __future__ import annotations

import enum
import json
import os
import sys
import tempfile
import threading
import unittest
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from fractions import Fraction
from functools import partial
from pathlib import Path
from typing import Any
from unittest import mock

import parallel_executor_tasks as tasks

from uncertis.foundations import (
    BLOCK_RNG_RULE,
    BlockExecutionError,
    CheckpointError,
    SeedLineage,
    block_ranges,
    block_seed,
    block_stream,
    canonical_json,
    derive_seed,
    merge_tree,
    parallel_executor,
    run_blocks,
    run_named_tasks,
    sha256_digest,
)
from uncertis.statistics import RunningMoments

_M = (1 << 64) - 1


def _mix(state: int) -> int:
    """SplitMix64 finalizer written out again from its definition."""
    z = (state + 0x9E3779B97F4A7C15) & _M
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M
    return z ^ (z >> 31)


def _independent_block_seed(root: int, index: int) -> int:
    """Seed of block ``index`` by the path rule, recomputed in the test."""
    state = _mix(root)
    text = 0x6A09E667F3BCC909
    for byte in b"block":
        text = _mix(text ^ byte)
    state = _mix(state ^ text)
    return _mix(state ^ _mix(index))


def _flat(results: tuple[list[float], ...]) -> list[float]:
    """Concatenate block samples in block order."""
    return [x for block in results for x in block]


def _moments_combine(a: list[float], b: list[float]) -> list[float]:
    """Merge two ``[count, mean, m2]`` summaries by the pairwise rule."""
    na, nb = a[0], b[0]
    n = na + nb
    delta = b[1] - a[1]
    return [n, a[1] + delta * nb / n, a[2] + b[2] + delta * delta * na * nb / n]


def _summary(samples: list[float]) -> list[float]:
    """Return ``[count, mean, m2]`` of one block through RunningMoments."""
    m = RunningMoments(samples)
    return [float(m.count), m.mean, m.sum_of_squared_deviations]


class BlockStreamTests(unittest.TestCase):
    """The logical blocks and their seeds do not depend on execution."""

    def test_ranges_cover_exactly(self) -> None:
        """Ranges are contiguous, of size B, the last holding the rest."""
        self.assertEqual(block_ranges(10, 4), ((0, 4), (4, 8), (8, 10)))
        self.assertEqual(block_ranges(8, 4), ((0, 4), (4, 8)))
        self.assertEqual(block_ranges(0, 4), ())
        with self.assertRaises(ValueError):
            block_ranges(5, 0)
        with self.assertRaises(ValueError):
            block_ranges(-1, 2)

    def test_seed_matches_independent_recomputation(self) -> None:
        """block_seed equals the path rule recomputed from its definition."""
        for root in (0, 7, 2024, 2**63 + 5):
            for index in (0, 1, 2, 17, 10**6):
                self.assertEqual(
                    block_seed(root, index), _independent_block_seed(root, index)
                )
        self.assertEqual(block_seed(7, 3), derive_seed(7, "block", 3))
        self.assertEqual(block_stream(7, 3).seed, block_seed(7, 3))

    def test_seeds_are_distinct_and_pinned(self) -> None:
        """Distinct indices and roots give distinct seeds; one value is pinned."""
        seeds = {block_seed(11, i) for i in range(5000)}
        self.assertEqual(len(seeds), 5000)
        self.assertNotEqual(block_seed(11, 1), block_seed(12, 1))
        self.assertEqual(block_seed(0, 0), 12249330315137339008)

    def test_validation(self) -> None:
        """Bad seeds and indices are refused."""
        with self.assertRaises(ValueError):
            block_seed(1, -1)
        with self.assertRaises(ValueError):
            block_seed(-1, 0)
        with self.assertRaises(TypeError):
            block_seed(1.5, 0)  # type: ignore[arg-type]
        for bad in ("3", 3.0, True, None):
            with self.subTest(index=bad):
                with self.assertRaises(TypeError):
                    block_seed(7, bad)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    block_stream(7, bad)  # type: ignore[arg-type]


class MergeTreeTests(unittest.TestCase):
    """The reduction association is fixed by the item count."""

    def test_association_is_pairwise(self) -> None:
        """Five items reduce as ((0 1)(2 3)) 4."""
        shape = merge_tree(list("abcde"), lambda x, y: f"({x}{y})")
        self.assertEqual(shape, "(((ab)(cd))e)")
        self.assertEqual(merge_tree(["x"], lambda x, y: x + y), "x")
        self.assertEqual(merge_tree([1, 2, 3, 4, 5, 6], lambda x, y: x - y), 1)
        with self.assertRaises(ValueError):
            merge_tree([], lambda x, y: x)

    def test_floating_sum_differs_from_left_fold_but_is_fixed(self) -> None:
        """Pairwise association is reproduced exactly on every call."""
        data = [1e16, 1.0, -1e16, 1.0, 3.0, 1e-3, 7.0]
        first = merge_tree(data, lambda x, y: x + y)
        self.assertEqual(first, merge_tree(list(data), lambda x, y: x + y))
        left = 0.0
        for x in data:
            left += x
        self.assertNotEqual(first, left)


class RunBlocksEqualityTests(unittest.TestCase):
    """Serial, thread and process runs give the same bytes."""

    N_BLOCKS = 12

    def test_serial_thread_process_bitwise(self) -> None:
        """All executors and worker counts return identical block results."""
        base = run_blocks(
            tasks.sample_block, self.N_BLOCKS, root_seed=2024, executor="serial"
        )
        for index, block in enumerate(base.results):
            rng = block_stream(2024, index).generator()
            self.assertEqual(block, [rng.random() for _ in range(tasks.BLOCK)])
        cases = [("thread", 1), ("thread", 2), ("thread", 4)]
        cases += [("process", 1), ("process", 2), ("process", 4)]
        for executor, workers in cases:
            with self.subTest(executor=executor, workers=workers):
                run = run_blocks(
                    tasks.sample_block,
                    self.N_BLOCKS,
                    root_seed=2024,
                    executor=executor,
                    workers=workers,
                )
                self.assertEqual(run.results, base.results)
                self.assertEqual(run.block_digests, base.block_digests)
                self.assertEqual(run.computed, tuple(range(self.N_BLOCKS)))
                self.assertEqual(run.resumed, ())

    def test_completion_order_does_not_matter(self) -> None:
        """Early blocks finishing last still come back in block order."""
        base = run_blocks(tasks.sample_block, 8, root_seed=5)
        run = run_blocks(
            tasks.sample_block_slow_early,
            8,
            root_seed=5,
            executor="thread",
            workers=4,
        )
        self.assertEqual(run.results, base.results)

    def test_physical_chunking_changes_nothing(self) -> None:
        """Samples are the same for other worker counts and in-flight caps."""
        n_samples = 700
        blocks = len(block_ranges(n_samples, tasks.BLOCK))
        flat = {}
        for workers, cap in ((1, 1), (2, 2), (3, 9), (5, 5)):
            run = run_blocks(
                tasks.sample_block,
                blocks,
                root_seed=99,
                executor="thread",
                workers=workers,
                max_in_flight=cap,
                block_size=tasks.BLOCK,
                n_samples=n_samples,
            )
            flat[(workers, cap)] = _flat(run.results)[:n_samples]
        reference = flat[(1, 1)]
        self.assertEqual(len(reference), n_samples)
        for key, values in flat.items():
            self.assertEqual(values, reference, key)

    def test_reduction_is_bitwise_across_workers_and_matches_one_pass(self) -> None:
        """RunningMoments.merge in the tree is fixed and agrees with exact values."""
        blocks = 16
        reduced = []
        for executor, workers in (
            ("serial", 1),
            ("thread", 2),
            ("thread", 4),
            ("process", 2),
        ):
            run = run_blocks(
                tasks.moments_block,
                blocks,
                root_seed=31,
                executor=executor,
                workers=workers,
                combine=lambda a, b: a.merge(b),
            )
            reduced.append(run.reduced)
        for other in reduced[1:]:
            self.assertEqual(other.count, reduced[0].count)
            self.assertEqual(other.mean, reduced[0].mean)
            self.assertEqual(
                other.sum_of_squared_deviations,
                reduced[0].sum_of_squared_deviations,
            )
        run = run_blocks(tasks.sample_block, blocks, root_seed=31)
        samples = _flat(run.results)
        n = len(samples)
        exact_mean = sum(Fraction(x) for x in samples) / n
        exact_m2 = sum((Fraction(x) - exact_mean) ** 2 for x in samples)
        merged = reduced[0]
        self.assertEqual(merged.count, n)
        self.assertLess(abs(merged.mean - float(exact_mean)), 1e-15)
        m2 = merged.sum_of_squared_deviations
        self.assertLess(abs(m2 - float(exact_m2)) / float(exact_m2), 1e-12)
        single = RunningMoments(samples)
        self.assertLess(abs(single.mean - merged.mean), 1e-15)
        self.assertLess(abs(single.sum_of_squared_deviations - m2) / m2, 1e-12)
        # The hand-written pairwise formula agrees as an independent route.
        summary = merge_tree(
            [_summary(block) for block in run.results], _moments_combine
        )
        self.assertLess(abs(summary[2] - float(exact_m2)) / float(exact_m2), 1e-12)

    def test_process_reduction_matches_serial(self) -> None:
        """A process run reduces to the same bits as the serial run."""
        serial = run_blocks(
            tasks.sample_block, 6, root_seed=3, combine=lambda a, b: a + b
        )
        proc = run_blocks(
            tasks.sample_block,
            6,
            root_seed=3,
            executor="process",
            workers=2,
            combine=_concat,
        )
        self.assertEqual(serial.reduced, proc.reduced)


def _concat(a: list[float], b: list[float]) -> list[float]:
    """Concatenate two block results."""
    return a + b


class ProcessRefusalTests(unittest.TestCase):
    """Process mode never switches executor silently."""

    def test_unpicklable_callables_are_refused(self) -> None:
        """A lambda and a nested function raise TypeError in process mode."""

        def nested(index: int, stream: object) -> int:
            return index

        for bad in (lambda i, s: i, nested):
            with self.assertRaises(TypeError) as ctx:
                run_blocks(bad, 2, root_seed=1, executor="process", workers=2)
            self.assertIn("picklable", str(ctx.exception))
        run = run_blocks(lambda i, s: i, 3, root_seed=1, executor="thread", workers=2)
        self.assertEqual(run.results, (0, 1, 2))

    def test_argument_validation(self) -> None:
        """Invalid settings are refused before any block runs."""
        calls: list[int] = []

        def task(index: int, stream: object) -> int:
            calls.append(index)
            return index

        bad_args: list[dict[str, object]] = [
            {"executor": "fork"},
            {"workers": 0},
            {"workers": 2},
            {"executor": "thread", "workers": 2, "max_in_flight": 1},
            {"block_size": 0},
            {"n_samples": 10},
            {"n_samples": 10, "block_size": 4},
            {"root_seed": -1},
            {"checkpoint": "x.json"},
        ]
        for extra in bad_args:
            kwargs: dict[str, object] = {"root_seed": 1}
            kwargs.update(extra)
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                run_blocks(task, 2, **kwargs)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            run_blocks(task, -1, root_seed=1)
        with self.assertRaises(ValueError):
            run_blocks(task, 0, root_seed=1, combine=lambda a, b: a)
        self.assertEqual(calls, [])
        empty = run_blocks(task, 0, root_seed=1)
        self.assertEqual(empty.results, ())


class FailureTests(unittest.TestCase):
    """A failing block is reported with its index; nothing is dropped."""

    def test_serial_failure_carries_index_and_partial_results(self) -> None:
        """Serial stops at the failing block and keeps earlier results."""
        task = partial(tasks.fail_at, bad=3)
        with self.assertRaises(BlockExecutionError) as ctx:
            run_blocks(task, 6, root_seed=4)
        err = ctx.exception
        self.assertEqual(err.block_index, 3)
        self.assertEqual(sorted(err.completed), [0, 1, 2])
        self.assertIsInstance(err.__cause__, ValueError)
        self.assertIn("block 3", str(err))

    def test_thread_and_process_failure_report_lowest_failed_index(self) -> None:
        """A failure stops submission and every other submitted block is kept."""
        for executor in ("thread", "process"):
            with self.subTest(executor=executor):
                self._check_stop_submitting(executor)

    def _check_stop_submitting(self, executor: str) -> None:
        """Run 10 blocks with block 2 failing and check the submit invariant."""
        log: dict[str, Any] = {"seen": False, "submitted": [], "late": []}
        pool_name = (
            "ThreadPoolExecutor" if executor == "thread" else "ProcessPoolExecutor"
        )
        base = getattr(parallel_executor, pool_name)
        real_wait = parallel_executor.wait

        class Logging(base):  # type: ignore[misc]
            """Pool that records every submitted block index."""

            def submit(self, fn, /, *args, **kwargs):  # type: ignore[no-untyped-def]
                log["submitted"].append(args[1])
                if log["seen"]:
                    log["late"].append(args[1])
                return super().submit(fn, *args, **kwargs)

        def spying_wait(futures, **kw):  # type: ignore[no-untyped-def]
            done, rest = real_wait(futures, **kw)
            if any(f.exception() is not None for f in done):
                log["seen"] = True
            return done, rest

        with (
            mock.patch.object(parallel_executor, pool_name, Logging),
            mock.patch.object(parallel_executor, "wait", spying_wait),
            self.assertRaises(BlockExecutionError) as ctx,
        ):
            run_blocks(
                partial(tasks.fail_at, bad=2),
                10,
                root_seed=4,
                executor=executor,
                workers=2,
            )
        err = ctx.exception
        self.assertEqual(err.block_index, 2)
        self.assertIsInstance(err.__cause__, ValueError)
        self.assertEqual(log["late"], [])
        self.assertEqual(set(err.completed), set(log["submitted"]) - {2})
        self.assertLessEqual({0, 1}, set(err.completed))

    def test_worker_crash_reports_the_pool_not_one_block(self) -> None:
        """A dead worker names the blocks in flight, not an innocent block."""
        with tempfile.TemporaryDirectory() as tmp:
            task = partial(
                tasks.gated_attribution,
                started=os.path.join(tmp, "started"),
                never=os.path.join(tmp, "never"),
            )
            with self.assertRaises(BlockExecutionError) as ctx:
                run_blocks(
                    task, 4, root_seed=4, executor="process", workers=2, max_in_flight=2
                )
        err = ctx.exception
        self.assertIsNone(err.block_index)
        self.assertEqual(err.in_flight, (1, 2))
        self.assertEqual(sorted(err.completed), [0])
        self.assertIn("pool broke", str(err))
        self.assertIsInstance(err.__cause__, BrokenProcessPool)

    def test_crash_after_a_finished_block_keeps_partial_results(self) -> None:
        """A pool found broken at the next submit still reports its state.

        Block 1 dies only after block 0's manifest write has finished, and the
        write waits until the pool is marked broken, so the next ``submit``
        raises ``BrokenProcessPool`` in every run.
        """
        captured: list[Any] = []

        class Capturing(ProcessPoolExecutor):
            def submit(self, fn, /, *args, **kwargs):  # type: ignore[no-untyped-def]
                future = super().submit(fn, *args, **kwargs)
                captured.append(future)
                return future

        real_write = parallel_executor._write_atomic
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.json"
            gate = os.path.join(tmp, "gate")

            def write_then_open_gate(target: Path, text: str) -> None:
                real_write(target, text)
                if not os.path.exists(gate):
                    open(gate, "w").close()
                    captured[1].exception(timeout=60)

            with (
                mock.patch.object(
                    parallel_executor, "_write_atomic", write_then_open_gate
                ),
                mock.patch.object(parallel_executor, "ProcessPoolExecutor", Capturing),
                self.assertRaises(BlockExecutionError) as ctx,
            ):
                run_blocks(
                    partial(tasks.gated_crash_after_finish, gate=gate),
                    6,
                    root_seed=1,
                    executor="process",
                    workers=2,
                    max_in_flight=2,
                    checkpoint=path,
                    config_digest="c",
                )
            err = ctx.exception
            self.assertIsNone(err.block_index)
            self.assertEqual(sorted(err.completed), [0])
            self.assertEqual(err.in_flight, (1,))
            self.assertIsInstance(err.__cause__, BrokenProcessPool)
            doc = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(sorted(int(k) for k in doc["blocks"]), [0])

    def test_exit_exceptions_propagate_unwrapped_in_every_mode(self) -> None:
        """SystemExit from a task is not wrapped, serial, thread or process."""
        for executor, workers in (("serial", 1), ("thread", 2), ("process", 2)):
            with self.subTest(executor=executor), self.assertRaises(SystemExit):
                run_blocks(
                    tasks.exit_block, 3, root_seed=1, executor=executor, workers=workers
                )

    def test_in_flight_cap_is_respected(self) -> None:
        """Exactly max_in_flight blocks run at once, never more."""
        for cap in (4, 2):
            with self.subTest(cap=cap):
                self.assertEqual(self._peak_concurrency(cap), cap)

    def _peak_concurrency(self, cap: int) -> int:
        """Return the peak number of blocks running together under ``cap``."""
        lock = threading.Lock()
        state = {"now": 0, "peak": 0}
        barrier = threading.Barrier(cap)

        def task(index: int, stream: object) -> int:
            with lock:
                state["now"] += 1
                state["peak"] = max(state["peak"], state["now"])
            barrier.wait(timeout=30)
            with lock:
                state["now"] -= 1
            return index

        run_blocks(
            task, 12, root_seed=1, executor="thread", workers=cap, max_in_flight=cap
        )
        return state["peak"]


class CheckpointTests(unittest.TestCase):
    """Checkpoint, interruption, resume and refusal of bad manifests."""

    def setUp(self) -> None:
        """Create a scratch directory."""
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "run.json"

    def _run(self, task: Callable[[int, object], object] | None = None, **kw: object):
        """Run 8 blocks with this test's checkpoint and default settings."""
        settings: dict[str, object] = {
            "root_seed": 77,
            "checkpoint": self.path,
            "config_digest": "cfg-1",
            "block_size": tasks.BLOCK,
            "n_samples": 8 * tasks.BLOCK - 5,
        }
        settings.update(kw)
        return run_blocks(task or tasks.sample_block, 8, **settings)  # type: ignore[arg-type]

    def test_interrupted_run_resumes_to_the_uninterrupted_result(self) -> None:
        """A failure at block 5 then a rerun gives exactly 8 blocks, once each."""
        reference = run_blocks(tasks.sample_block, 8, root_seed=77)
        with self.assertRaises(BlockExecutionError):
            self._run(partial(tasks.fail_at, bad=5))
        doc = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(sorted(int(k) for k in doc["blocks"]), [0, 1, 2, 3, 4])
        calls: list[int] = []

        def counting(index: int, stream: object) -> list[float]:
            calls.append(index)
            return tasks.sample_block(index, stream)  # type: ignore[arg-type]

        run = self._run(counting)
        self.assertEqual(calls, [5, 6, 7])
        self.assertEqual(run.resumed, (0, 1, 2, 3, 4))
        self.assertEqual(run.computed, (5, 6, 7))
        self.assertEqual(len(run.results), 8)
        self.assertEqual(run.results, reference.results)
        self.assertEqual(run.block_digests, reference.block_digests)
        self.assertEqual(len(_flat(run.results)), 8 * tasks.BLOCK)
        again = self._run(counting)
        self.assertEqual(calls, [5, 6, 7])
        self.assertEqual(again.computed, ())
        self.assertEqual(again.results, reference.results)

    def test_parallel_interruption_then_serial_resume(self) -> None:
        """Process failure, then a thread resume, equals a clean serial run."""
        reference = run_blocks(tasks.sample_block, 8, root_seed=77)
        with self.assertRaises(BlockExecutionError):
            self._run(partial(tasks.fail_at, bad=4), executor="process", workers=2)
        run = self._run(executor="thread", workers=3)
        self.assertEqual(run.results, reference.results)
        self.assertEqual(sorted(run.resumed + run.computed), list(range(8)))
        self.assertEqual(len(set(run.resumed) & set(run.computed)), 0)

    def test_manifest_contents(self) -> None:
        """The manifest records seed, sizes, config and per-block digests."""
        self._run()
        doc = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(doc["schema_version"], 1)
        self.assertEqual(doc["root_seed"], 77)
        self.assertEqual(doc["n_blocks"], 8)
        self.assertEqual(doc["block_size"], tasks.BLOCK)
        self.assertEqual(doc["n_samples"], 8 * tasks.BLOCK - 5)
        self.assertEqual(doc["config_digest"], "cfg-1")
        self.assertEqual(doc["rng_rule"], BLOCK_RNG_RULE)
        self.assertEqual(len(doc["blocks"]), 8)
        self.assertTrue(doc["blocks"]["0"]["digest"].startswith("sha256:"))
        self.assertEqual(os.listdir(self.path.parent), ["run.json"])

    def _edit(
        self, change: Callable[[dict[str, object]], None], *, redigest: bool
    ) -> None:
        """Rewrite the manifest after applying ``change``.

        With ``redigest`` the whole-file digest is recomputed, so the check
        under test is the one reached after the file digest has passed.
        """
        doc = json.loads(self.path.read_text(encoding="utf-8"))
        doc.pop("manifest_digest", None)
        change(doc)
        if redigest:
            doc["manifest_digest"] = sha256_digest(canonical_json(doc))
        self.path.write_text(json.dumps(doc), encoding="utf-8")

    def test_corrupt_and_mismatched_checkpoints_are_refused(self) -> None:
        """Every kind of damage or mismatch raises CheckpointError."""
        self._run()
        good = self.path.read_text(encoding="utf-8")

        def tamper_result(d: dict[str, object]) -> None:
            d["blocks"]["2"]["result"][0] = 0.5  # type: ignore[index]

        def bad_key(d: dict[str, object]) -> None:
            d["blocks"]["9"] = d["blocks"]["0"]  # type: ignore[index]

        def text_key(d: dict[str, object]) -> None:
            d["blocks"]["x"] = d["blocks"]["0"]  # type: ignore[index]

        def lone_entry(d: dict[str, object]) -> None:
            d["blocks"]["1"] = {"digest": "x"}  # type: ignore[index]

        def version(d: dict[str, object]) -> None:
            d["schema_version"] = 2

        def float_seed(d: dict[str, object]) -> None:
            d["root_seed"] = 77.0

        def bool_version(d: dict[str, object]) -> None:
            d["schema_version"] = True

        def no_table(d: dict[str, object]) -> None:
            d["blocks"] = []

        cases = (
            ("result", tamper_result, False, "manifest digest"),
            ("result", tamper_result, True, "block 2 fails its digest"),
            ("range", bad_key, True, "block '9' is out of range"),
            ("key", text_key, True, "key 'x' invalid"),
            ("entry", lone_entry, True, "block 1 is malformed"),
            ("version", version, True, "differs in 'schema_version'"),
            ("float seed", float_seed, True, "differs in 'root_seed'"),
            ("bool version", bool_version, True, "differs in 'schema_version'"),
            ("table", no_table, True, "no block table"),
        )
        for name, change, redigest, message in cases:
            with self.subTest(name=name, redigest=redigest):
                self.path.write_text(good, encoding="utf-8")
                self._edit(change, redigest=redigest)
                with self.assertRaises(CheckpointError) as ctx:
                    self._run()
                self.assertIn(message, str(ctx.exception))
        self.path.write_text(good, encoding="utf-8")
        doc = json.loads(good)
        del doc["manifest_digest"]
        self.path.write_text(json.dumps(doc), encoding="utf-8")
        with self.assertRaises(CheckpointError):
            self._run()
        self.path.write_text(good, encoding="utf-8")
        for name, kw in (
            ("seed", {"root_seed": 78}),
            ("config", {"config_digest": "cfg-2"}),
            ("block size", {"block_size": 32, "n_samples": 8 * 32}),
            ("n_samples", {"n_samples": 8 * tasks.BLOCK - 6}),
        ):
            with self.subTest(name=name), self.assertRaises(CheckpointError):
                self._run(**kw)
        with self.assertRaises(CheckpointError):
            run_blocks(
                tasks.sample_block,
                9,
                root_seed=77,
                checkpoint=self.path,
                config_digest="cfg-1",
                block_size=tasks.BLOCK,
                n_samples=9 * tasks.BLOCK - 5,
            )
        for junk in ("", "{", "[1]", good[: len(good) // 2], "null"):
            with self.subTest(junk=junk[:8]):
                self.path.write_text(junk, encoding="utf-8")
                with self.assertRaises(CheckpointError):
                    self._run()
        self.path.write_text(good, encoding="utf-8")
        self.assertEqual(len(self._run().resumed), 8)

    def test_results_must_be_plain_finite_json(self) -> None:
        """Checkpointing refuses NaN and non-JSON results, not silently."""
        with self.assertRaises(BlockExecutionError) as ctx:
            self._run(tasks.nan_block, n_samples=None, block_size=None)
        self.assertIsInstance(ctx.exception.__cause__, ValueError)
        self.assertFalse(self.path.exists())
        with self.assertRaises(BlockExecutionError) as ctx:
            self._run(tasks.object_block, n_samples=None, block_size=None)
        self.assertIsInstance(ctx.exception.__cause__, TypeError)
        free = run_blocks(tasks.object_block, 2, root_seed=1)
        self.assertEqual(free.results, ({1, 2, 3}, {1, 2, 3}))
        self.assertIsNone(free.block_digests)

    def test_checkpointed_results_are_json_decoded_for_all_blocks(self) -> None:
        """Tuples become lists for computed and resumed blocks alike."""

        def pair(index: int, stream: object) -> tuple[int, float]:
            return (index, index / 4)

        first = self._run(pair, n_samples=None, block_size=None)
        self.assertEqual(first.results[3], [3, 0.75])
        second = self._run(pair, n_samples=None, block_size=None)
        self.assertEqual(second.results, first.results)

    def test_replace_failure_keeps_old_manifest_and_leaves_no_temp_file(self) -> None:
        """A write that fails midway leaves the previous manifest readable."""
        with self.assertRaises(BlockExecutionError):
            self._run(partial(tasks.fail_at, bad=3))
        before = self.path.read_text(encoding="utf-8")
        with (
            mock.patch("os.replace", side_effect=OSError("disk full")),
            self.assertRaises(CheckpointError) as ctx,
        ):
            self._run()
        self.assertIn(str(self.path), str(ctx.exception))
        self.assertIn("disk full", str(ctx.exception))
        self.assertEqual(sorted(ctx.exception.completed), [0, 1, 2])
        self.assertEqual(self.path.read_text(encoding="utf-8"), before)
        self.assertEqual(os.listdir(self.path.parent), ["run.json"])
        self.assertEqual(len(self._run().results), 8)

    def test_permission_error_is_retried_on_windows_then_reported(self) -> None:
        """A manifest held open is retried a few times, then named in the error."""
        real = os.replace
        failures = {"left": 2}

        def flaky(src: str, dst: object) -> None:
            if failures["left"] > 0:
                failures["left"] -= 1
                raise PermissionError("held open")
            real(src, dst)  # type: ignore[arg-type]

        with (
            mock.patch("sys.platform", "win32"),
            mock.patch("time.sleep") as sleeper,
            mock.patch("os.replace", side_effect=flaky),
        ):
            run = self._run()
        self.assertEqual(len(run.results), 8)
        self.assertEqual(sleeper.call_count, 2)
        failures["left"] = 10**6
        self.path.unlink()
        with (
            mock.patch("sys.platform", "win32"),
            mock.patch("time.sleep"),
            mock.patch("os.replace", side_effect=flaky),
            self.assertRaises(CheckpointError) as ctx,
        ):
            self._run()
        self.assertIn(str(self.path), str(ctx.exception))
        self.assertIn("PermissionError", str(ctx.exception))
        self.assertEqual(sorted(ctx.exception.completed), [])
        self.assertEqual(os.listdir(self.path.parent), [])

    @unittest.skipUnless(sys.platform == "win32", "needs Windows file locking")
    def test_manifest_held_open_on_windows(self) -> None:
        """A reader that keeps the manifest open makes the run fail clearly."""
        with self.assertRaises(BlockExecutionError):
            self._run(partial(tasks.fail_at, bad=7))
        with (
            open(self.path, encoding="utf-8"),
            mock.patch("time.sleep"),
            self.assertRaises(CheckpointError) as ctx,
        ):
            self._run()
        self.assertIn(str(self.path), str(ctx.exception))
        self.assertEqual(len(self._run().results), 8)

    def test_unencodable_result_is_a_block_error_with_partial_state(self) -> None:
        """A result that is not JSON stops the run and keeps earlier blocks."""

        def task(index: int, stream: object) -> object:
            return {1} if index == 2 else index

        for executor, workers in (("serial", 1), ("thread", 2)):
            self.path.unlink(missing_ok=True)
            with self.subTest(executor=executor):
                with self.assertRaises(BlockExecutionError) as ctx:
                    self._run(
                        task,
                        executor=executor,
                        workers=workers,
                        block_size=None,
                        n_samples=None,
                    )
                self.assertEqual(ctx.exception.block_index, 2)
                self.assertIsInstance(ctx.exception.__cause__, TypeError)
                self.assertIn(0, ctx.exception.completed)
                doc = json.loads(self.path.read_text(encoding="utf-8"))
                self.assertIn("0", doc["blocks"])
                self.assertNotIn("2", doc["blocks"])

    def test_blocks_still_running_are_recorded_after_an_encoding_failure(self) -> None:
        """A block that finishes after another block's bad result is kept."""
        seen = threading.Event()
        real = parallel_executor._jsonable

        def spying(result: Any, index: int) -> Any:
            try:
                return real(result, index)
            finally:
                if index == 1:
                    seen.set()

        def task(index: int, stream: object) -> object:
            if index == 1:
                return {1}
            if index == 0:
                seen.wait(timeout=30)
            return index

        with (
            mock.patch.object(parallel_executor, "_jsonable", spying),
            self.assertRaises(BlockExecutionError) as ctx,
        ):
            self._run(
                task, executor="thread", workers=2, block_size=None, n_samples=None
            )
        self.assertEqual(ctx.exception.block_index, 1)
        completed = sorted(ctx.exception.completed)
        self.assertIn(0, completed)
        self.assertNotIn(1, completed)
        doc = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(sorted(int(k) for k in doc["blocks"]), completed)

    def test_int_subclass_arguments_resume(self) -> None:
        """An IntEnum seed gives a header that its own checkpoint matches."""

        class Seed(enum.IntEnum):
            A = 77

        first = self._run(root_seed=Seed.A)
        second = self._run(root_seed=Seed.A)
        self.assertEqual(second.resumed, tuple(range(8)))
        self.assertEqual(second.results, first.results)
        self.assertEqual(self._run(root_seed=77).computed, ())

    def test_stale_temp_file_does_not_disturb_resume(self) -> None:
        """A temporary file from a killed writer is ignored."""
        stale = self.path.parent / "run.json.abc.tmp"
        stale.write_text("{ half written", encoding="utf-8")
        run = self._run()
        self.assertEqual(len(run.results), 8)
        self.assertTrue(stale.exists())


class LegacyUnchangedTests(unittest.TestCase):
    """SeedLineage and run_named_tasks keep their seeds and ordering."""

    def test_named_tasks_seeds_are_the_legacy_values(self) -> None:
        """Seeds pinned from the code before this change (legacy snapshot)."""
        lineage = SeedLineage(7)
        out = run_named_tasks(lineage, ["a", "b"], lambda n, s: (n, s), workers=2)
        self.assertEqual(out, [("a", 5110590963689712367), ("b", 2321777437203964611)])
        self.assertEqual(
            lineage.record(),
            (("tasks/a", 5110590963689712367), ("tasks/b", 2321777437203964611)),
        )
        self.assertNotEqual(block_seed(7, 0), derive_seed(7, "tasks", "a"))

    def test_block_rule_name_is_versioned(self) -> None:
        """The rule name records its version."""
        self.assertTrue(BLOCK_RNG_RULE.endswith("-v1"))


if __name__ == "__main__":
    unittest.main()
