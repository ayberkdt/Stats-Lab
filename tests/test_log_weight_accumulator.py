"""Tests for the log-weight accumulator and the non-finite stream policy."""

from __future__ import annotations

import copy
import hashlib
import itertools
import math
import pickle
import random
import unittest
from fractions import Fraction

from probstat.foundations import block_stream, merge_tree, run_blocks
from probstat.statistics import (
    LogWeightAccumulator,
    NonFiniteCounts,
    RunningMoments,
    WeightedRunningMoments,
)

LN2 = math.log(2.0)

# SHA-256 of the hex floats produced by the recipe below, computed with the
# accumulators as they were before the non-finite policy was added.
FROZEN_DIGEST = "22dbd6544ce2788fdda542e0720336d8947b2f42d38e8afa75412003e2045d06"


def _frozen_recipe() -> str:
    """Return the digest of a fixed battery of existing-call outputs.

    The data come from ``random()`` only and the skewness enters with 12
    significant digits, because ``gauss`` and ``M_2 ** 1.5`` go through
    the C library, whose last bit is not guaranteed on every platform.
    """
    rng = random.Random(20261204)
    xs = [1e9 + 6.0 * (rng.random() - 0.5) for _ in range(240)]
    ws = [rng.random() * (0.0 if i % 17 == 0 else 5.0) for i in range(240)]
    out: list[float] = []
    whole = RunningMoments(xs)
    parts = [RunningMoments(xs[i : i + 37]) for i in range(0, 240, 37)]
    merged = parts[0]
    for part in parts[1:]:
        merged = merged.merge(part)
    for acc in (whole, merged):
        out += [
            float(acc.count),
            acc.mean,
            acc.variance(),
            acc.variance(ddof=1),
            float(f"{acc.skewness():.12e}"),
            acc.excess_kurtosis(),
            acc.standard_error(),
        ]
    pairs = list(zip(xs, ws, strict=True))
    weighted = WeightedRunningMoments(pairs)
    wparts = [WeightedRunningMoments(pairs[i : i + 37]) for i in range(0, 240, 37)]
    wmerged = wparts[0]
    for part in wparts[1:]:
        wmerged = wmerged.merge(part)
    for wacc in (weighted, wmerged):
        out += [
            float(wacc.count),
            wacc.total_weight,
            wacc.effective_sample_size,
            wacc.mean,
            wacc.variance(),
            wacc.variance(kind="frequency"),
            wacc.variance(kind="reliability"),
        ]
    return hashlib.sha256(" ".join(v.hex() for v in out).encode()).hexdigest()


def _exact_moments(xs: list[Fraction]) -> tuple[Fraction, Fraction]:
    """Exact mean and population variance of rational data."""
    n = len(xs)
    mean = sum(xs, Fraction(0)) / n
    var = sum(((x - mean) ** 2 for x in xs), Fraction(0)) / n
    return mean, var


def _exact_weighted(
    xs: list[Fraction], ws: list[Fraction]
) -> tuple[Fraction, Fraction]:
    """Exact weighted mean and population-weighted variance."""
    total = sum(ws, Fraction(0))
    mean = sum((w * x for w, x in zip(ws, xs, strict=True)), Fraction(0)) / total
    var = (
        sum(
            (w * (x - mean) ** 2 for w, x in zip(ws, xs, strict=True)),
            Fraction(0),
        )
        / total
    )
    return mean, var


def _rel(a: float, b: Fraction) -> float:
    """Relative error of a float against an exact fraction."""
    return float(abs(Fraction(a) - b) / abs(b))


def _log_weight_task(index: int, stream: object) -> tuple[object, object, object]:
    """Block task: moments, weighted moments and log-weights of one block."""
    rng = stream.generator()  # type: ignore[attr-defined]
    xs = [1e12 + rng.random() for _ in range(500)]
    logs = [rng.uniform(-900.0, 900.0) for _ in range(500)]
    logs[index % 500] = -math.inf
    return (
        RunningMoments(xs),
        WeightedRunningMoments(
            zip(xs, [math.exp(-abs(v) / 900) for v in logs], strict=True)
        ),
        LogWeightAccumulator(logs),
    )


def _combine(left: tuple[object, ...], right: tuple[object, ...]) -> tuple[object, ...]:
    """Merge two block triples componentwise."""
    return tuple(a.merge(b) for a, b in zip(left, right, strict=True))  # type: ignore[attr-defined]


def _state(triple: tuple[object, ...]) -> tuple[str, ...]:
    """Bit-level summary of a block triple."""
    m, w, g = triple
    return (
        float(m.count).hex(),  # type: ignore[attr-defined]
        m.mean.hex(),  # type: ignore[attr-defined]
        m.variance().hex(),  # type: ignore[attr-defined]
        w.mean.hex(),  # type: ignore[attr-defined]
        w.variance().hex(),  # type: ignore[attr-defined]
        g.log_total_weight.hex(),  # type: ignore[attr-defined]
        g.effective_sample_size.hex(),  # type: ignore[attr-defined]
        g.max_normalized_weight.hex(),  # type: ignore[attr-defined]
    )


class ExistingOutputsUnchangedTests(unittest.TestCase):
    """Existing calls give the same bits as before the policy was added."""

    def test_digest_of_old_outputs(self) -> None:
        """A battery of existing-call outputs hashes to the stored digest."""
        self.assertEqual(_frozen_recipe(), FROZEN_DIGEST)

    def test_default_policy_is_raise(self) -> None:
        """The default is the previous behaviour: refuse non-finite input."""
        self.assertEqual(RunningMoments().nonfinite_policy, "raise")
        self.assertEqual(WeightedRunningMoments().nonfinite_policy, "raise")
        self.assertEqual(LogWeightAccumulator().nonfinite_policy, "raise")
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                RunningMoments().push(bad)
            with self.assertRaises(ValueError):
                WeightedRunningMoments().push(bad, 1.0)
            with self.assertRaises(ValueError):
                WeightedRunningMoments().push(1.0, bad)
        with self.assertRaises(ValueError):
            WeightedRunningMoments().push(1.0, -1.0)

    def test_count_policy_on_finite_data_is_bit_identical(self) -> None:
        """With nothing to exclude the two policies agree bit for bit."""
        rng = random.Random(5)
        xs = [1e9 + rng.gauss(0.0, 2.0) for _ in range(100)]
        ws = [rng.random() for _ in xs]
        a, b = RunningMoments(xs), RunningMoments(xs, nonfinite="count")
        for name in ("mean", "count"):
            self.assertEqual(getattr(a, name), getattr(b, name))
        self.assertEqual(a.variance().hex(), b.variance().hex())
        self.assertEqual(a.skewness().hex(), b.skewness().hex())
        self.assertEqual(a.excess_kurtosis().hex(), b.excess_kurtosis().hex())
        pairs = list(zip(xs, ws, strict=True))
        wa = WeightedRunningMoments(pairs)
        wb = WeightedRunningMoments(pairs, nonfinite="count")
        self.assertEqual(wa.mean.hex(), wb.mean.hex())
        self.assertEqual(wa.variance().hex(), wb.variance().hex())
        self.assertEqual(wb.nonfinite_counts.total, 0)


class NonFinitePolicyTests(unittest.TestCase):
    """The count policy excludes, counts and reports."""

    def test_running_moments_count_excludes_and_reports(self) -> None:
        """Excluded values leave the moments of the finite sub-stream."""
        finite = [1.0, 2.5, -3.0, 4.0]
        mixed = [1.0, math.nan, 2.5, math.inf, -3.0, -math.inf, 4.0, math.nan]
        acc = RunningMoments(mixed, nonfinite="count")
        ref = RunningMoments(finite)
        self.assertEqual(acc.count, 4)
        self.assertEqual(acc.observed_count, 8)
        self.assertEqual(acc.nonfinite_counts, NonFiniteCounts(2, 1, 1))
        self.assertEqual(acc.nonfinite_counts.total, 4)
        self.assertEqual(acc.mean.hex(), ref.mean.hex())
        self.assertEqual(acc.variance().hex(), ref.variance().hex())
        self.assertIn("nonfinite_excluded=4", repr(acc))
        self.assertNotIn("nonfinite", repr(ref))
        with self.assertRaises(ValueError):
            acc.require_no_exclusions()
        ref.require_no_exclusions()

    def test_weighted_count_excludes_whole_pair(self) -> None:
        """A non-finite value or weight excludes the pair; negative still fails."""
        pairs = [(1.0, 2.0), (math.nan, 1.0), (3.0, math.inf), (5.0, 1.0)]
        acc = WeightedRunningMoments(pairs, nonfinite="count")
        ref = WeightedRunningMoments([(1.0, 2.0), (5.0, 1.0)])
        self.assertEqual(acc.count, 2)
        self.assertEqual(acc.nonfinite_counts, NonFiniteCounts(1, 1, 0))
        self.assertEqual(acc.mean.hex(), ref.mean.hex())
        self.assertEqual(acc.variance().hex(), ref.variance().hex())
        with self.assertRaises(ValueError):
            acc.push(1.0, -1.0)
        with self.assertRaises(ValueError):
            acc.require_no_exclusions()

    def test_merge_adds_counts_and_refuses_mixed_policies(self) -> None:
        """Counts add through merges; different policies cannot be merged."""
        a = RunningMoments([1.0, math.nan], nonfinite="count")
        b = RunningMoments([math.inf, 3.0, 4.0], nonfinite="count")
        merged = a.merge(b)
        self.assertEqual(merged.nonfinite_counts, NonFiniteCounts(1, 1, 0))
        self.assertEqual(merged.count, 3)
        empty = RunningMoments(nonfinite="count")
        self.assertEqual(empty.merge(a).nonfinite_counts.nan, 1)
        self.assertEqual(a.merge(empty).nonfinite_counts.nan, 1)
        with self.assertRaises(ValueError):
            a.merge(RunningMoments([1.0]))
        w1 = WeightedRunningMoments([(1.0, 1.0), (math.nan, 1.0)], nonfinite="count")
        w2 = WeightedRunningMoments([(2.0, 3.0), (1.0, math.nan)], nonfinite="count")
        self.assertEqual(w1.merge(w2).nonfinite_counts.nan, 2)
        with self.assertRaises(ValueError):
            w1.merge(WeightedRunningMoments())
        g1 = LogWeightAccumulator([0.0, math.nan], nonfinite="count")
        g2 = LogWeightAccumulator([math.inf, 1.0], nonfinite="count")
        self.assertEqual(g1.merge(g2).nonfinite_counts, NonFiniteCounts(1, 1, 0))
        with self.assertRaises(ValueError):
            g1.merge(LogWeightAccumulator())

    def test_policy_validation(self) -> None:
        """Unknown policies and non-real inputs are refused under both policies."""
        with self.assertRaises(ValueError):
            RunningMoments(nonfinite="ignore")
        with self.assertRaises(TypeError):
            RunningMoments(nonfinite=1)  # type: ignore[arg-type]
        for policy in ("raise", "count"):
            with self.assertRaises(TypeError):
                RunningMoments(nonfinite=policy).push("1")  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                RunningMoments(nonfinite=policy).push(True)
            with self.assertRaises(TypeError):
                LogWeightAccumulator(nonfinite=policy).push(None)  # type: ignore[arg-type]

    def test_counts_record_arithmetic(self) -> None:
        """The record sums componentwise."""
        a, b = NonFiniteCounts(1, 2, 3), NonFiniteCounts(4, 5, 6)
        self.assertEqual(a.plus(b), NonFiniteCounts(5, 7, 9))
        self.assertEqual(a.plus(b).total, 21)


class LogWeightExactTests(unittest.TestCase):
    """ESS, normalized weights and sums against exact Fractions."""

    EXPONENTS = (0, 3, -2, 5, 5, 1, -7, 2)

    def _reference(self, ks: list[int]) -> tuple[Fraction, Fraction, Fraction]:
        """Exact total weight, ESS and largest normalized weight of 2**k."""
        ws = [Fraction(2) ** k for k in ks]
        total = sum(ws, Fraction(0))
        ess = total * total / sum((w * w for w in ws), Fraction(0))
        return total, ess, max(ws) / total

    def test_small_stream_with_zero_weight(self) -> None:
        """Dyadic weights plus one zero weight match exact arithmetic."""
        ks = list(self.EXPONENTS)
        total, ess, top = self._reference(ks)
        acc = LogWeightAccumulator()
        for i, k in enumerate(ks):
            acc.push(k * LN2)
            if i == 3:
                acc.push(-math.inf)
        self.assertEqual(acc.count, len(ks) + 1)
        self.assertEqual(acc.zero_count, 1)
        self.assertEqual(acc.positive_count, len(ks))
        self.assertLess(_rel(acc.effective_sample_size, ess), 1e-13)
        self.assertLess(_rel(acc.max_normalized_weight, top), 1e-13)
        self.assertLess(abs(acc.log_total_weight - math.log(float(total))), 1e-13)
        self.assertAlmostEqual(acc.log_max_weight, 5 * LN2, places=13)
        for k in ks:
            exact = Fraction(2) ** k / total
            self.assertLess(_rel(acc.normalized_weight(k * LN2), exact), 1e-13)
        self.assertEqual(acc.normalized_weight(-math.inf), 0.0)

    def test_linear_scale_push_matches(self) -> None:
        """push_weight of rational weights agrees with exact ESS."""
        ws = [Fraction(1, 2), Fraction(3), Fraction(0), Fraction(7, 4), Fraction(1)]
        acc = LogWeightAccumulator()
        for w in ws:
            acc.push_weight(float(w))
        total = sum(ws, Fraction(0))
        ess = total * total / sum((w * w for w in ws), Fraction(0))
        self.assertLess(_rel(acc.effective_sample_size, ess), 1e-14)
        self.assertEqual(acc.zero_count, 1)
        with self.assertRaises(ValueError):
            acc.push_weight(-1.0)
        with self.assertRaises(ValueError):
            acc.push_weight(math.inf)

    def test_equal_and_dominant_weights(self) -> None:
        """Boundary cases of the effective sample size."""
        equal = LogWeightAccumulator([3.0] * 10)
        self.assertAlmostEqual(equal.effective_sample_size, 10.0, places=12)
        self.assertAlmostEqual(equal.max_normalized_weight, 0.1, places=15)
        dominant = LogWeightAccumulator([0.0, -800.0, -800.0, -900.0])
        self.assertAlmostEqual(dominant.effective_sample_size, 1.0, places=15)
        self.assertAlmostEqual(dominant.max_normalized_weight, 1.0, places=15)

    def test_extreme_magnitudes(self) -> None:
        """Weights near exp(+800) and exp(-800) do not overflow or underflow."""
        with self.assertRaises(OverflowError):
            math.exp(800.0)
        self.assertEqual(math.exp(-800.0), 0.0)
        for sign in (1, -1):
            ks = [sign * k for k in (1100, 1150, 1152, 1153, 1153, 1160)]
            logs = [k * LN2 for k in ks]
            total, ess, top = self._reference(ks)
            acc = LogWeightAccumulator(logs)
            # The log-weights are the doubles nearest k ln 2, so each weight
            # differs from 2**k by a relative error up to about 1e-13.
            self.assertLess(_rel(acc.effective_sample_size, ess), 5e-11)
            self.assertLess(_rel(acc.max_normalized_weight, top), 5e-11)
            ref_log = math.log(float(total / Fraction(2) ** max(ks))) + max(ks) * LN2
            self.assertLess(abs(acc.log_total_weight - ref_log), 1e-10)
            self.assertTrue(math.isfinite(acc.log_sum_squared_weights))
            self.assertTrue(1.0 <= acc.effective_sample_size <= len(ks))

    def test_log_sum_squares_consistent(self) -> None:
        """exp(2 log_total - log_sum_squares) is the effective sample size."""
        acc = LogWeightAccumulator([0.5, -1.0, 2.0, 2.0, -3.0])
        ess = math.exp(2.0 * acc.log_total_weight - acc.log_sum_squared_weights)
        self.assertAlmostEqual(ess, acc.effective_sample_size, places=12)

    def test_empty_and_all_zero(self) -> None:
        """Quantities that need a positive weight refuse; sums are -inf."""
        for acc in (LogWeightAccumulator(), LogWeightAccumulator([-math.inf] * 3)):
            self.assertEqual(acc.log_total_weight, -math.inf)
            self.assertEqual(acc.log_sum_squared_weights, -math.inf)
            for name in (
                "effective_sample_size",
                "max_normalized_weight",
                "log_max_weight",
            ):
                with self.assertRaises(ValueError):
                    getattr(acc, name)
            with self.assertRaises(ValueError):
                acc.normalized_weight(0.0)
        self.assertIn("zeros=3", repr(LogWeightAccumulator([-math.inf] * 3)))

    def test_nonfinite_log_weights(self) -> None:
        """NaN and +inf raise by default and are counted on request."""
        for bad in (math.nan, math.inf):
            with self.assertRaises(ValueError):
                LogWeightAccumulator().push(bad)
        acc = LogWeightAccumulator(
            [0.0, math.nan, -math.inf, math.inf, 1.0], nonfinite="count"
        )
        self.assertEqual(acc.count, 3)
        self.assertEqual(acc.zero_count, 1)
        self.assertEqual(acc.nonfinite_counts, NonFiniteCounts(1, 1, 0))
        self.assertIn("nonfinite_excluded=2", repr(acc))
        with self.assertRaises(ValueError):
            acc.require_no_exclusions()
        clean = LogWeightAccumulator([0.0, -math.inf, 1.0])
        self.assertEqual(
            acc.effective_sample_size.hex(), clean.effective_sample_size.hex()
        )
        with self.assertRaises(ValueError):
            acc.normalized_weight(math.nan)

    def test_input_order_independent_to_rounding(self) -> None:
        """Permuting a stream changes the results only at rounding level."""
        rng = random.Random(11)
        logs = [rng.uniform(-30.0, 30.0) for _ in range(200)]
        base = LogWeightAccumulator(logs)
        for _ in range(5):
            rng.shuffle(logs)
            other = LogWeightAccumulator(logs)
            self.assertLess(abs(other.log_total_weight - base.log_total_weight), 1e-12)
            self.assertLess(
                abs(other.effective_sample_size / base.effective_sample_size - 1),
                1e-12,
            )


class MergeInvarianceTests(unittest.TestCase):
    """Every partition and merge order of a 12-value stream agrees."""

    LOGS = [
        0.25,
        -1.5,
        3.0,
        -math.inf,
        2.0,
        -0.75,
        3.0,
        1.25,
        -4.0,
        0.0,
        2.5,
        -2.0,
    ]
    VALUES = [
        1e12 + 0.5,
        1e12 - 1.25,
        1e12 + 2.0,
        1e12 + 0.0,
        1e12 - 3.5,
        1e12 + 1.75,
        1e12 + 0.25,
        1e12 - 0.75,
        1e12 + 4.0,
        1e12 - 2.0,
        1e12 + 3.0,
        1e12 - 1.0,
    ]
    WEIGHTS = [2.0, 1.0, 0.0, 3.0, 0.5, 1.5, 4.0, 0.25, 2.5, 1.0, 0.75, 3.5]

    def test_contiguous_compositions_with_empty_blocks(self) -> None:
        """All 2**11 contiguous splits, with empty blocks interleaved."""
        n = len(self.LOGS)
        whole_g = LogWeightAccumulator(self.LOGS)
        whole_m = RunningMoments(self.VALUES)
        pairs = list(zip(self.VALUES, self.WEIGHTS, strict=True))
        whole_w = WeightedRunningMoments(pairs)
        exact_mean, exact_var = _exact_moments([Fraction(v) for v in self.VALUES])
        exact_wmean, exact_wvar = _exact_weighted(
            [Fraction(v) for v in self.VALUES], [Fraction(w) for w in self.WEIGHTS]
        )
        for mask in range(1 << (n - 1)):
            cuts = [0] + [i + 1 for i in range(n - 1) if mask >> i & 1] + [n]
            g = LogWeightAccumulator()
            m = RunningMoments()
            w = WeightedRunningMoments()
            for lo, hi in itertools.pairwise(cuts):
                g = g.merge(LogWeightAccumulator(self.LOGS[lo:hi]))
                g = g.merge(LogWeightAccumulator())
                m = RunningMoments().merge(m).merge(RunningMoments(self.VALUES[lo:hi]))
                w = w.merge(WeightedRunningMoments(pairs[lo:hi])).merge(
                    WeightedRunningMoments()
                )
            self.assertEqual(g.count, n)
            self.assertEqual(g.zero_count, 1)
            self.assertLess(abs(g.log_total_weight - whole_g.log_total_weight), 1e-13)
            self.assertLess(
                abs(g.effective_sample_size / whole_g.effective_sample_size - 1), 1e-13
            )
            self.assertLess(
                abs(g.max_normalized_weight / whole_g.max_normalized_weight - 1), 1e-13
            )
            self.assertEqual(m.count, n)
            self.assertLess(_rel(m.mean, exact_mean), 1e-15)
            self.assertLess(_rel(m.variance(), exact_var), 1e-12)
            self.assertLess(_rel(w.mean, exact_wmean), 1e-15)
            self.assertLess(_rel(w.variance(), exact_wvar), 1e-12)
        self.assertLess(_rel(whole_m.variance(), exact_var), 1e-12)
        self.assertLess(_rel(whole_w.variance(), exact_wvar), 1e-12)

    @staticmethod
    def _growth_strings(n: int, blocks: int) -> list[tuple[int, ...]]:
        """Return every restricted-growth string of length n with <= blocks labels."""
        out: list[tuple[int, ...]] = []

        def extend(prefix: tuple[int, ...], used: int) -> None:
            if len(prefix) == n:
                out.append(prefix)
                return
            for label in range(min(used + 1, blocks)):
                extend((*prefix, label), max(used, label + 1))

        extend((0,), 1)
        return out

    def test_all_set_partitions_into_three_blocks(self) -> None:
        """Every partition into at most 3 blocks; merge order cycles through all 6."""
        n = len(self.LOGS)
        whole = LogWeightAccumulator(self.LOGS)
        exact_mean, exact_var = _exact_moments([Fraction(v) for v in self.VALUES])
        orders = list(itertools.permutations(range(3)))
        strings = self._growth_strings(n, 3)
        # Set partitions of 12 elements into at most 3 blocks:
        # S(12,1) + S(12,2) + S(12,3) = 1 + 2047 + 86526.
        self.assertEqual(len(strings), 1 + 2047 + 86526)
        for seen, labels in enumerate(strings):
            blocks = [[i for i in range(n) if labels[i] == b] for b in range(3)]
            gs = [LogWeightAccumulator(self.LOGS[i] for i in blk) for blk in blocks]
            ms = [RunningMoments(self.VALUES[i] for i in blk) for blk in blocks]
            o = orders[seen % 6]
            g = gs[o[0]].merge(gs[o[1]]).merge(gs[o[2]])
            m = ms[o[0]].merge(ms[o[1]]).merge(ms[o[2]])
            self.assertLess(
                abs(g.effective_sample_size / whole.effective_sample_size - 1), 1e-13
            )
            self.assertLess(abs(g.log_total_weight - whole.log_total_weight), 1e-13)
            self.assertLess(_rel(m.mean, exact_mean), 1e-15)
            self.assertLess(_rel(m.variance(), exact_var), 1e-12)

    def test_merge_is_associative_to_rounding_for_log_weights(self) -> None:
        """Left and right association of the same chunks agree closely."""
        chunks = [LogWeightAccumulator(self.LOGS[i : i + 3]) for i in range(0, 12, 3)]
        left = chunks[0].merge(chunks[1]).merge(chunks[2]).merge(chunks[3])
        right = chunks[0].merge(chunks[1].merge(chunks[2].merge(chunks[3])))
        tree = merge_tree(chunks, lambda a, b: a.merge(b))
        for other in (right, tree):
            self.assertLess(abs(left.log_total_weight - other.log_total_weight), 1e-14)
            self.assertLess(
                abs(left.effective_sample_size / other.effective_sample_size - 1), 1e-14
            )

    def test_merge_leaves_operands_unchanged(self) -> None:
        """Merging returns a new object and keeps both inputs."""
        a, b = LogWeightAccumulator([0.0, 1.0]), LogWeightAccumulator([5.0, -math.inf])
        before = (repr(a), repr(b))
        merged = a.merge(b)
        self.assertEqual((repr(a), repr(b)), before)
        self.assertEqual(merged.count, 4)
        with self.assertRaises(TypeError):
            a.merge(RunningMoments())  # type: ignore[arg-type]


class LargeOffsetTests(unittest.TestCase):
    """Data near 1e12 keep their moments (acceptance fixture AF-06)."""

    def test_offset_moments_exact(self) -> None:
        """Mean and variance of 1e12 + k/16 data against exact arithmetic."""
        rng = random.Random(3)
        raw = [rng.randrange(-64, 65) for _ in range(400)]
        xs = [1e12 + k / 16.0 for k in raw]
        ex = [Fraction(10**12) + Fraction(k, 16) for k in raw]
        mean, var = _exact_moments(ex)
        # Naive one-pass formula loses essentially all digits here.
        naive = sum(x * x for x in xs) / len(xs) - (sum(xs) / len(xs)) ** 2
        self.assertGreater(abs(naive - float(var)) / float(var), 1e-3)
        blocks = [xs[i : i + 53] for i in range(0, 400, 53)]
        acc = merge_tree(
            [RunningMoments(b, nonfinite="count") for b in blocks],
            lambda a, b: a.merge(b),
        )
        self.assertLess(_rel(acc.mean, mean), 1e-15)
        self.assertLess(_rel(acc.variance(), var), 1e-12)
        ws = [Fraction(1 + (k % 5), 2) for k in raw]
        wmean, wvar = _exact_weighted(ex, ws)
        wacc = merge_tree(
            [
                WeightedRunningMoments(
                    zip(b, [float(w) for w in ws[i : i + 53]], strict=True),
                    nonfinite="count",
                )
                for b, i in zip(blocks, range(0, 400, 53), strict=True)
            ],
            lambda a, b: a.merge(b),
        )
        self.assertLess(_rel(wacc.mean, wmean), 1e-15)
        self.assertLess(_rel(wacc.variance(), wvar), 1e-12)

    def test_offset_with_excluded_values(self) -> None:
        """Counted exclusions do not disturb the moments of the finite part."""
        base = [1e12 + k / 8.0 for k in range(-20, 21)]
        noisy: list[float] = []
        for i, x in enumerate(base):
            noisy.append(x)
            if i % 7 == 0:
                noisy.append((math.nan, math.inf, -math.inf)[i % 3])
        acc = RunningMoments(noisy, nonfinite="count")
        ref = RunningMoments(base)
        self.assertEqual(acc.mean.hex(), ref.mean.hex())
        self.assertEqual(acc.variance().hex(), ref.variance().hex())
        self.assertEqual(acc.nonfinite_counts.total, len(noisy) - len(base))
        self.assertEqual(acc.observed_count, len(noisy))


class BlockExecutorTests(unittest.TestCase):
    """merge_tree over run_blocks results is independent of the worker count."""

    N_BLOCKS = 8

    def _run(self, executor: str, workers: int) -> tuple[str, ...]:
        """Run the blocks and return the bit-level summary of the reduction."""
        run = run_blocks(
            _log_weight_task,
            self.N_BLOCKS,
            root_seed=77,
            executor=executor,
            workers=workers,
            combine=_combine,
        )
        return _state(run.reduced)  # type: ignore[arg-type]

    def test_workers_give_identical_bits(self) -> None:
        """1, 2 and 4 workers, threads and processes, equal the serial run."""
        base = self._run("serial", 1)
        for executor, workers in (
            ("thread", 1),
            ("thread", 2),
            ("thread", 4),
            ("process", 2),
        ):
            with self.subTest(executor=executor, workers=workers):
                self.assertEqual(self._run(executor, workers), base)

    def test_matches_manual_tree_and_pooled_moments(self) -> None:
        """The reduction equals a hand-built merge tree and the pooled moments."""
        run = run_blocks(_log_weight_task, 5, root_seed=9, combine=_combine)
        manual = merge_tree(list(run.results), _combine)
        self.assertEqual(_state(run.reduced), _state(manual))  # type: ignore[arg-type]
        xs: list[float] = []
        for index in range(5):
            rng = block_stream(9, index).generator()
            xs += [1e12 + rng.random() for _ in range(500)]
        mean, var = _exact_moments([Fraction(x) for x in xs])
        moments = run.reduced[0]  # type: ignore[index]
        self.assertEqual(moments.count, 2500)
        self.assertLess(_rel(moments.mean, mean), 1e-15)
        self.assertLess(_rel(moments.variance(), var), 1e-12)


class ReviewFixTests(unittest.TestCase):
    """Representation, normalized weights, clamps and old pickles."""

    def test_weighted_repr_and_observed_count(self) -> None:
        """The weighted accumulator names its exclusions and offered pairs."""
        acc = WeightedRunningMoments(
            [(1.0, 1.0), (math.nan, 1.0), (3.0, 2.0), (2.0, math.inf)],
            nonfinite="count",
        )
        self.assertEqual(acc.count, 2)
        self.assertEqual(acc.observed_count, 4)
        self.assertIn("nonfinite_excluded=2", repr(acc))
        self.assertIn("count=2", repr(acc))
        clean = WeightedRunningMoments([(1.0, 1.0)])
        self.assertNotIn("nonfinite", repr(clean))
        self.assertEqual(clean.observed_count, 1)
        empty = WeightedRunningMoments([(math.inf, 1.0)], nonfinite="count")
        self.assertIn("nonfinite_excluded=1", repr(empty))
        self.assertEqual(
            repr(WeightedRunningMoments()), "WeightedRunningMoments(count=0)"
        )

    def test_normalized_weight_large_shift(self) -> None:
        """The shift cancels: exact two-term closed form near 1e5 and 5e307."""
        acc = LogWeightAccumulator([1e5, 1e5 - 0.5])
        # exp(0) / (1 + exp(-0.5)), the second log-weight is exactly 1e5 - 0.5.
        exact = 1.0 / (1.0 + math.exp(-0.5))
        self.assertLess(abs(acc.normalized_weight(1e5) / exact - 1.0), 4e-16)
        other = math.exp(-0.5) / (1.0 + math.exp(-0.5))
        self.assertLess(abs(acc.normalized_weight(1e5 - 0.5) / other - 1.0), 4e-16)
        self.assertEqual(
            LogWeightAccumulator([5e307, 5e307]).normalized_weight(5e307), 0.5
        )
        for logs in ([1e5, 1e5 - 0.5, -math.inf, 1e5 - 3.0], [-800.0, -801.0], [2.0]):
            a = LogWeightAccumulator(logs)
            self.assertEqual(
                a.normalized_weight(a.log_max_weight), a.max_normalized_weight
            )

    def test_ess_clamped_to_positive_count(self) -> None:
        """Rounding cannot push the ESS above the number of positive weights."""
        acc = LogWeightAccumulator([-1e-16, 1e-16, 0.0])
        self.assertLessEqual(acc.effective_sample_size, 3.0)
        self.assertGreaterEqual(acc.effective_sample_size, 1.0)
        rng = random.Random(8)
        for _ in range(60):
            n = rng.randrange(2, 400)
            logs = [rng.uniform(-1e-15, 1e-15) for _ in range(n)]
            a = LogWeightAccumulator(logs)
            self.assertTrue(1.0 <= a.effective_sample_size <= a.positive_count)

    def test_log_sum_squares_beyond_double_range(self) -> None:
        """2m beyond the double range gives inf, while log_total_weight is finite."""
        acc = LogWeightAccumulator([1e308])
        self.assertEqual(acc.log_total_weight, 1e308)
        self.assertEqual(acc.log_sum_squared_weights, math.inf)
        self.assertEqual(
            LogWeightAccumulator([-1e308]).log_sum_squared_weights, -math.inf
        )

    def test_old_style_state_loads_with_defaults(self) -> None:
        """A state without the policy slots restores policy raise and no exclusions."""
        for cls, data in (
            (RunningMoments, [1.0, 2.0, 4.0]),
            (WeightedRunningMoments, [(1.0, 1.0), (2.0, 3.0)]),
        ):
            source = cls(data)
            state = source.__reduce_ex__(2)[2]
            self.assertIsInstance(state, tuple)
            slots = {
                k: v for k, v in state[1].items() if k not in ("_policy", "_excluded")
            }
            self.assertEqual(len(slots), len(state[1]) - 2)
            restored = cls.__new__(cls)
            restored.__setstate__((None, slots))
            self.assertEqual(restored.nonfinite_policy, "raise")
            self.assertEqual(restored.nonfinite_counts, NonFiniteCounts())
            self.assertEqual(repr(restored), repr(source))
            self.assertEqual(restored.merge(source).count, 2 * source.count)
            restored.require_no_exclusions()
            if cls is RunningMoments:
                restored.push(5.0)
                self.assertEqual(restored.count, 4)
            else:
                restored.push(5.0, 1.0)
                self.assertEqual(restored.count, 3)
            with self.assertRaises(ValueError):
                restored.push(math.nan)
            with self.assertRaises(TypeError):
                restored.__setstate__(5)

    def test_pickle_and_copy_keep_policy_and_counts(self) -> None:
        """Round trips keep the count policy and the exclusion counts."""
        acc = RunningMoments([1.0, math.nan, 2.0], nonfinite="count")
        wacc = WeightedRunningMoments([(1.0, math.inf), (2.0, 1.0)], nonfinite="count")
        for obj in (acc, wacc):
            for clone in (pickle.loads(pickle.dumps(obj)), copy.deepcopy(obj)):
                self.assertEqual(clone.nonfinite_policy, "count")
                self.assertEqual(clone.nonfinite_counts, obj.nonfinite_counts)
                self.assertEqual(repr(clone), repr(obj))


if __name__ == "__main__":
    unittest.main()
