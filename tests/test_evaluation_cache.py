"""Tests for the evaluation context (ADR-0432, MR-01-07, fixture MI-05 stale cache)."""

from __future__ import annotations

import math
import threading
import unittest

from uncertis.numerics import (
    EvaluationContext,
    EvaluationKey,
    StaleEvaluationError,
    ThreadOwnershipError,
    point_bytes,
)


class Counter:
    """A callback that counts its invocations and returns a fixed result."""

    def __init__(self, result: object) -> None:
        """Store the result."""
        self.result = result
        self.n = 0

    def __call__(self) -> object:
        """Count and return."""
        self.n += 1
        return self.result


class HitMissTests(unittest.TestCase):
    """Counters keep lookups, hits, misses and calls apart."""

    def test_second_lookup_is_a_hit_without_a_call(self) -> None:
        """Same point, same kind: one call, one miss, one hit."""
        ctx = EvaluationContext()
        f = Counter(2.5)
        first = ctx.evaluate("value", (1.0, 2.0), f)
        second = ctx.evaluate("value", (1.0, 2.0), f)
        self.assertEqual((first.value, first.from_cache), ((2.5,), False))
        self.assertEqual((second.value, second.from_cache), ((2.5,), True))
        stats = ctx.statistics()
        self.assertEqual(
            (stats.lookups, stats.hits, stats.misses, stats.calls, stats.entries),
            (2, 1, 1, 1, 1),
        )
        self.assertEqual(f.n, 1)

    def test_point_is_compared_by_exact_bytes(self) -> None:
        """A one-ulp change and a sign of zero are different points."""
        ctx = EvaluationContext()
        f = Counter(1.0)
        ctx.evaluate("value", (1.0,), f)
        ctx.evaluate("value", (math.nextafter(1.0, 2.0),), f)
        ctx.evaluate("value", (0.0,), f)
        ctx.evaluate("value", (-0.0,), f)
        self.assertEqual(f.n, 4)
        self.assertNotEqual(point_bytes((0.0,)), point_bytes((-0.0,)))
        ctx.evaluate("value", (1.0,), f)
        self.assertEqual(f.n, 4)

    def test_kind_and_direction_are_part_of_the_entry(self) -> None:
        """Different kinds or directions never share an entry."""
        ctx = EvaluationContext()
        f = Counter((1.0, 2.0))
        x = (0.5, 0.5)
        ctx.evaluate("gradient", x, f)
        ctx.evaluate("value", x, f)
        ctx.evaluate("jvp", x, f, direction=(1.0, 0.0))
        ctx.evaluate("jvp", x, f, direction=(0.0, 1.0))
        ctx.evaluate("jvp", x, f, direction=(1.0, 0.0))
        self.assertEqual(f.n, 4)

    def test_joint_call_fills_several_kinds_with_one_call(self) -> None:
        """Misses exceed calls when one call serves two kinds."""
        ctx = EvaluationContext()
        calls = []

        def both() -> dict[str, object]:
            calls.append(1)
            return {"value": 3.0, "gradient": (1.0, 2.0)}

        out = ctx.evaluate_joint(("value", "gradient"), (1.0, 1.0), both)
        self.assertEqual(out["gradient"].value, (1.0, 2.0))
        stats = ctx.statistics()
        self.assertEqual(
            (stats.lookups, stats.misses, stats.calls, stats.stores), (2, 2, 1, 2)
        )
        ctx.evaluate_joint(("value", "gradient"), (1.0, 1.0), both)
        ctx.evaluate("value", (1.0, 1.0), Counter(0.0))
        stats = ctx.statistics()
        self.assertEqual((stats.hits, stats.misses, stats.calls), (3, 2, 1))
        self.assertEqual(len(calls), 1)

    def test_eviction_respects_the_bound(self) -> None:
        """Oldest entry goes first; evictions are counted."""
        ctx = EvaluationContext(max_entries=2)
        f = Counter(1.0)
        for v in (1.0, 2.0, 3.0):
            ctx.evaluate("value", (v,), f)
        stats = ctx.statistics()
        self.assertEqual((stats.entries, stats.evictions), (2, 1))
        ctx.evaluate("value", (1.0,), f)  # evicted, recomputed
        self.assertEqual(f.n, 4)


class InvalidationTests(unittest.TestCase):
    """Any key field change empties the cache; stale use is refused."""

    FIELDS = (
        ("model_version", 2),
        ("draw_id", 7),
        ("fidelity", "high"),
        ("mesh", "fine"),
        ("units", "SI"),
        ("backend", "numpy"),
    )

    def test_every_field_invalidates(self) -> None:
        """Changing each of the six fields forces a new call."""
        for name, new in self.FIELDS:
            with self.subTest(field=name):
                ctx = EvaluationContext(EvaluationKey())
                f = Counter(1.0)
                ctx.evaluate("value", (1.0,), f)
                self.assertTrue(ctx.update_key(**{name: new}))
                self.assertEqual(ctx.statistics().entries, 0)
                again = ctx.evaluate("value", (1.0,), f)
                self.assertFalse(again.from_cache)
                self.assertEqual(f.n, 2)
                self.assertEqual(ctx.statistics().invalidations, 1)

    def test_same_key_does_not_invalidate(self) -> None:
        """Setting an equal key keeps the entries."""
        ctx = EvaluationContext(EvaluationKey(model_version=1))
        f = Counter(1.0)
        ctx.evaluate("value", (1.0,), f)
        self.assertFalse(ctx.set_key(EvaluationKey(model_version=1)))
        ctx.evaluate("value", (1.0,), f)
        self.assertEqual((f.n, ctx.statistics().invalidations), (1, 0))

    def test_stale_record_and_expected_key_are_refused(self) -> None:
        """MI-05 stale cache: an old record or key is refused, not refreshed."""
        ctx = EvaluationContext(EvaluationKey(model_version=1))
        f = Counter(4.0)
        old = ctx.evaluate("value", (1.0,), f)
        self.assertIs(ctx.check_fresh(old), old)
        ctx.update_key(model_version=2)
        with self.assertRaises(StaleEvaluationError):
            ctx.check_fresh(old)
        with self.assertRaises(StaleEvaluationError):
            ctx.evaluate(
                "value", (1.0,), f, expected_key=EvaluationKey(model_version=1)
            )
        self.assertEqual(f.n, 1)  # the refused call did not run the model
        new = ctx.evaluate(
            "value", (1.0,), f, expected_key=EvaluationKey(model_version=2)
        )
        self.assertEqual(new.key.model_version, 2)
        self.assertEqual(f.n, 2)

    def test_key_fields_are_validated(self) -> None:
        """NaN and unhashable fields are refused."""
        with self.assertRaises(ValueError):
            EvaluationKey(draw_id=float("nan"))
        with self.assertRaises(TypeError):
            EvaluationKey(mesh=[1, 2])


class FailureTests(unittest.TestCase):
    """A failed or non-finite callback is never a success and never stored."""

    def test_nan_callback_is_nonfinite_and_not_cached(self) -> None:
        """NaN, infinity: status nonfinite, value None, called again next time."""
        ctx = EvaluationContext()
        for bad in (float("nan"), (1.0, float("inf"))):
            f = Counter(bad)
            for _ in range(2):
                record = ctx.evaluate("value", (1.0,), f)
                self.assertEqual((record.status, record.value), ("nonfinite", None))
            self.assertEqual(f.n, 2)
        self.assertEqual(ctx.statistics().nonfinite, 4)
        self.assertEqual(ctx.statistics().entries, 0)

    def test_raising_callback_is_counted_and_not_cached(self) -> None:
        """An exception propagates; the call and the failure are counted."""
        ctx = EvaluationContext()

        def boom() -> float:
            raise RuntimeError("model failed")

        with self.assertRaises(RuntimeError):
            ctx.evaluate("value", (1.0,), boom)
        stats = ctx.statistics()
        self.assertEqual((stats.calls, stats.failures, stats.entries), (1, 1, 0))

    def test_bad_inputs(self) -> None:
        """Non-finite points and non-numeric results are refused."""
        ctx = EvaluationContext()
        with self.assertRaises(ValueError):
            ctx.evaluate("value", (float("nan"),), Counter(1.0))
        with self.assertRaises(TypeError):
            ctx.evaluate("value", (1.0,), Counter("text"))
        with self.assertRaises(ValueError):
            ctx.evaluate_joint(("a", "a"), (1.0,), lambda: {"a": 1.0})


class JointValidationTests(unittest.TestCase):
    """evaluate_joint validates every kind before it stores any."""

    def test_missing_kind_stores_nothing_and_counts_a_failure(self) -> None:
        """A result without the second kind leaves the cache empty."""
        ctx = EvaluationContext()
        with self.assertRaises(ValueError):
            ctx.evaluate_joint(("a", "b"), (1.0,), lambda: {"a": 1.0})
        stats = ctx.statistics()
        self.assertEqual((stats.entries, stats.stores, stats.failures), (0, 0, 1))
        self.assertEqual(stats.calls, 1)

    def test_non_numeric_kind_stores_nothing(self) -> None:
        """A text result for the second kind leaves the cache empty."""
        ctx = EvaluationContext()
        with self.assertRaises(TypeError):
            ctx.evaluate_joint(("a", "b"), (1.0,), lambda: {"a": 1.0, "b": "x"})
        stats = ctx.statistics()
        self.assertEqual((stats.entries, stats.stores, stats.failures), (0, 0, 1))


class ExactKeyTests(unittest.TestCase):
    """Points and key fields are compared exactly."""

    def test_large_integers_are_not_merged(self) -> None:
        """2**53 + 1 is refused instead of colliding with 2**53."""
        self.assertEqual(point_bytes((2**53,)), point_bytes((float(2**53),)))
        with self.assertRaises(ValueError):
            point_bytes((2**53 + 1,))
        with self.assertRaises(ValueError):
            point_bytes((10**400,))
        ctx = EvaluationContext()
        with self.assertRaises(ValueError):
            ctx.evaluate("value", (2**53 + 1,), Counter(1.0))

    def test_key_fields_tell_apart_type_and_sign_of_zero(self) -> None:
        """1, True and 1.0 differ; 0.0 and -0.0 differ; equal values match."""
        one, true, flt = (EvaluationKey(model_version=v) for v in (1, True, 1.0))
        self.assertNotEqual(one, true)
        self.assertNotEqual(one, flt)
        self.assertNotEqual(true, flt)
        self.assertNotEqual(EvaluationKey(fidelity=0.0), EvaluationKey(fidelity=-0.0))
        self.assertEqual(EvaluationKey(mesh=(1, "a")), EvaluationKey(mesh=(1, "a")))
        self.assertNotEqual(EvaluationKey(mesh=(1,)), EvaluationKey(mesh=(1.0,)))
        self.assertEqual(
            hash(EvaluationKey(model_version=3)), hash(EvaluationKey(model_version=3))
        )
        ctx = EvaluationContext(EvaluationKey(model_version=1))
        f = Counter(1.0)
        ctx.evaluate("value", (1.0,), f)
        for version in (True, 1.0):
            self.assertTrue(ctx.update_key(model_version=version))
            ctx.evaluate("value", (1.0,), f)
            ctx.update_key(model_version=1)
        self.assertEqual(f.n, 3)


class ThreadTests(unittest.TestCase):
    """No mutable state is shared across threads."""

    def test_other_thread_is_refused_and_spawn_is_independent(self) -> None:
        """Using the context from another thread raises; spawned ones are separate."""
        main = EvaluationContext(EvaluationKey(model_version=1))
        main.evaluate("value", (1.0,), Counter(1.0))
        outcome: dict[str, object] = {}

        def worker() -> None:
            try:
                main.evaluate("value", (1.0,), Counter(1.0))
            except ThreadOwnershipError:
                outcome["refused"] = True
            local = main.spawn()
            f = Counter(9.0)
            for _ in range(5):
                local.evaluate("value", (1.0,), f)
            outcome["stats"] = local.statistics()
            outcome["key"] = local.key
            outcome["calls"] = f.n

        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()
        self.assertTrue(outcome["refused"])
        self.assertIs(main._owner, threading.current_thread())
        self.assertEqual(outcome["calls"], 1)
        stats = outcome["stats"]
        self.assertEqual((stats.hits, stats.misses, stats.calls), (4, 1, 1))  # type: ignore[attr-defined]
        self.assertEqual(outcome["key"], EvaluationKey(model_version=1))
        # the main context is untouched by the worker
        mstats = main.statistics()
        self.assertEqual((mstats.lookups, mstats.calls), (1, 1))

    def test_two_threads_with_their_own_contexts_do_not_interfere(self) -> None:
        """Each thread counts only its own calls, whatever the interleaving."""
        template = EvaluationContext()
        results: dict[int, tuple[int, int]] = {}
        barrier = threading.Barrier(2)

        def work(index: int) -> None:
            ctx = template.spawn()
            barrier.wait()
            f = Counter(float(index))
            for k in range(200):
                ctx.evaluate("value", (float(k % 10),), f)
            results[index] = (f.n, ctx.statistics().hits)

        threads = [threading.Thread(target=work, args=(i,)) for i in (1, 2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(results, {1: (10, 190), 2: (10, 190)})


if __name__ == "__main__":
    unittest.main()
