"""Tests for extremes, call counters and persisted state of the accumulators."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import pickle
import random
import tempfile
import unittest
from collections import Counter
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

import streaming_state_tasks as tasks

from uncertis.core import (
    BlockRunCancelled,
    checkpoint_status,
    merge_tree,
    run_blocks,
)
from uncertis.stats.descriptive import (
    AccumulatorStateError,
    ExceedanceCounter,
    LogWeightAccumulator,
    ModelCallCounter,
    RunningCovariance,
    RunningMoments,
    WeightedRunningMoments,
)

# SHA-256 of the battery below, computed with the module of the base commit
# (fc630761) loaded from git before any change. The battery uses only
# addition, subtraction, multiplication, division and square roots (all
# correctly rounded) and ``random()`` / ``ldexp`` data, so it does not depend
# on the C library.
BASE_DIGEST = "a2a282b312163bb90a9ea3b6a4b4c433ff1ea52cebedb225d76c214b2778c33d"

# Pickles written by the base commit (protocol 4) of
#   RunningMoments([1.5, -2.0, 4.25, 0.125, 7.0, 3.0])
#   RunningMoments([1.0, nan, 3.0, inf, -2.5], nonfinite="count")
#   RunningCovariance(2) over (1,2), (2,1), (4,8), (0.5,0.25)
#   RunningMoments()
# The module path inside each pickle was changed from the removed name
# ``probstat.statistics.streaming`` to ``uncertis.stats.descriptive.streaming``
# (ADR-0464); the pickled state, which predates the extremes, is unchanged.
_BASE_PICKLES = {
    "moments": (
        "80049511010000000000008c24756e6365727469732e73746174732e64657363"
        "726970746976652e73747265616d696e67948c0e52756e6e696e674d6f6d656e"
        "74739493942981944e7d94288c065f636f756e74944b068c065f736869667494"
        "473ff80000000000008c055f6d65616e94473fea0000000000008c035f6d3294"
        "4740491f00000000008c035f6d33944740336380000000008c035f6d34944740"
        "8b128db00000028c075f706f6c696379948c057261697365948c095f6578636c"
        "756465649468008c0f4e6f6e46696e697465436f756e74739493942981947d94"
        "288c036e616e944b008c11706f7369746976655f696e66696e697479944b008c"
        "116e656761746976655f696e66696e697479944b007562758694622e"
    ),
    "moments_count": (
        "80049511010000000000008c24756e6365727469732e73746174732e64657363"
        "726970746976652e73747265616d696e67948c0e52756e6e696e674d6f6d656e"
        "74739493942981944e7d94288c065f636f756e74944b038c065f736869667494"
        "473ff00000000000008c055f6d65616e9447bfe00000000000008c035f6d3294"
        "47402f0000000000008c035f6d339447c0268000000000008c035f6d34944740"
        "5e0800000000008c075f706f6c696379948c05636f756e74948c095f6578636c"
        "756465649468008c0f4e6f6e46696e697465436f756e74739493942981947d94"
        "288c036e616e944b018c11706f7369746976655f696e66696e697479944b018c"
        "116e656761746976655f696e66696e697479944b007562758694622e"
    ),
    "covariance": (
        "800495dc000000000000008c24756e6365727469732e73746174732e64657363"
        "726970746976652e73747265616d696e67948c1152756e6e696e67436f766172"
        "69616e63659493942981944e7d94288c0a5f64696d656e73696f6e944b028c06"
        "5f636f756e74944b048c065f7368696674945d9428473ff00000000000004740"
        "00000000000000658c055f6d65616e945d9428473fec000000000001473fe9ff"
        "ffffffffff658c095f636f6d6f6d656e74945d94285d942847401cc000000000"
        "0047402e100000000000655d942847402e100000000000474042b60000000000"
        "6565758694622e"
    ),
    "empty_moments": (
        "80049511010000000000008c24756e6365727469732e73746174732e64657363"
        "726970746976652e73747265616d696e67948c0e52756e6e696e674d6f6d656e"
        "74739493942981944e7d94288c065f636f756e74944b008c065f736869667494"
        "4700000000000000008c055f6d65616e944700000000000000008c035f6d3294"
        "4700000000000000008c035f6d33944700000000000000008c035f6d34944700"
        "000000000000008c075f706f6c696379948c057261697365948c095f6578636c"
        "756465649468008c0f4e6f6e46696e697465436f756e74739493942981947d94"
        "288c036e616e944b008c11706f7369746976655f696e66696e697479944b008c"
        "116e656761746976655f696e66696e697479944b007562758694622e"
    ),
}

MOMENTS_DATA = [1.5, -2.0, 4.25, 0.125, 7.0, 3.0]
COVARIANCE_DATA = [(1.0, 2.0), (2.0, 1.0), (4.0, 8.0), (0.5, 0.25)]


def _battery(m: Any) -> str:
    """Return the digest of a fixed battery of existing-call outputs."""
    rng = random.Random(20261204)
    out: list[str] = []

    def hx(*values: float) -> None:
        out.extend(float(v).hex() for v in values)

    sets = {
        "offset": [1e9 + 6.0 * (rng.random() - 0.5) for _ in range(240)],
        "tiny": [1e-12 * (rng.random() - 0.5) for _ in range(101)],
        "mixed": [
            math.ldexp(rng.random() - 0.5, rng.randint(-20, 20)) for _ in range(173)
        ],
        "ints": [float(rng.randint(-5, 5)) for _ in range(64)],
    }
    for name, xs in sets.items():
        out.append(name)
        whole = m.RunningMoments(xs)
        left = m.RunningMoments()
        for i in range(0, len(xs), 37):
            left = left.merge(m.RunningMoments(xs[i : i + 37]))
        parts = [m.RunningMoments([x]) for x in xs]
        while len(parts) > 1:
            parts = [
                parts[i].merge(parts[i + 1]) if i + 1 < len(parts) else parts[i]
                for i in range(0, len(parts), 2)
            ]
        for acc in (whole, left, parts[0], whole.merge(m.RunningMoments())):
            hx(
                acc.count,
                acc.mean,
                acc.sum_of_squared_deviations,
                acc.variance(),
                acc.variance(ddof=1),
                acc.excess_kurtosis(),
                acc.standard_error(),
                acc.relative_standard_error(),
                acc._shift,
                acc._mean,
                acc._m2,
                acc._m3,
                acc._m4,
            )
            out.append(repr(acc))
        counted = m.RunningMoments(nonfinite="count")
        for i, x in enumerate(xs):
            counted.push(x)
            if i % 29 == 0:
                counted.push((math.nan, math.inf, -math.inf)[i % 3])
        hx(counted.count, counted.observed_count, counted.mean, counted._m2)
        out.append(repr(counted))
        ws = [rng.random() * (0.0 if i % 17 == 0 else 5.0) for i in range(len(xs))]
        pairs = list(zip(xs, ws, strict=True))
        wh = m.WeightedRunningMoments(pairs)
        wl = m.WeightedRunningMoments()
        for i in range(0, len(pairs), 37):
            wl = wl.merge(m.WeightedRunningMoments(pairs[i : i + 37]))
        for acc in (wh, wl):
            hx(
                acc.count,
                acc.total_weight,
                acc.mean,
                acc.effective_sample_size,
                acc.variance(),
                acc.variance(kind="frequency"),
                acc.variance(kind="reliability"),
                acc._s,
                acc._weight_sq,
            )
            out.append(repr(acc))
        cols = [
            (x, math.ldexp(x - math.fsum(xs) / len(xs), 3) + rng.random(), rng.random())
            for x in xs
        ]
        cw = m.RunningCovariance(3)
        cw.extend(cols)
        cl = m.RunningCovariance(3)
        for i in range(0, len(cols), 37):
            part = m.RunningCovariance(3)
            part.extend(cols[i : i + 37])
            cl = cl.merge(part)
        for acc in (cw, cl):
            hx(acc.count, *acc.mean)
            for ddof in (0, 1):
                for row in acc.covariance_matrix(ddof=ddof):
                    hx(*row)
            for row in acc.correlation_matrix():
                hx(*row)
        ec = m.ExceedanceCounter(threshold=xs[0])
        ec.extend(xs)
        ec2 = ec.merge(m.ExceedanceCounter(threshold=xs[0]))
        hx(ec2.trials, ec2.events, ec2.proportion, ec2.standard_error())
    return hashlib.sha256(" ".join(out).encode()).hexdigest()


def _exact_moments(xs: list[float]) -> tuple[Fraction, Fraction]:
    """Return the exact mean and centred second sum of floats (two passes)."""
    exact = [Fraction(x) for x in xs]
    mean = sum(exact, Fraction(0)) / len(exact)
    return mean, sum(((x - mean) ** 2 for x in exact), Fraction(0))


def _blocks(rng: random.Random, n: int, pieces: int) -> list[tuple[int, int]]:
    """Return ``pieces`` contiguous ranges of ``range(n)``, empty ones included."""
    cuts = sorted(rng.randint(0, n) for _ in range(pieces - 1))
    edges = [0, *cuts, n]
    return list(zip(edges[:-1], edges[1:], strict=True))


def _tree(items: list[Any], rng: random.Random) -> Any:
    """Merge accumulators in a random binary tree of adjacent items."""
    items = list(items)
    while len(items) > 1:
        i = rng.randrange(len(items) - 1)
        items[i : i + 2] = [items[i].merge(items[i + 1])]
    return items[0]


def _plain_json(value: Any) -> bool:
    """Return whether a state holds only dict, list, str, int and None."""
    if value is None or type(value) in (str, int):
        return True
    if type(value) is list:
        return all(_plain_json(v) for v in value)
    if type(value) is dict:
        return all(type(k) is str and _plain_json(v) for k, v in value.items())
    return False


def _roundtrip(state: dict[str, Any]) -> dict[str, Any]:
    """Pass a state through JSON text, refusing NaN and infinity."""
    return json.loads(json.dumps(state, allow_nan=False))  # type: ignore[no-any-return]


def _without_extremes(state: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a moment state with the extremes set to null."""
    state = copy.deepcopy(state)
    state["minimum"] = None
    state["maximum"] = None
    return state


class ExtremeTests(unittest.TestCase):
    """Minimum and maximum of RunningMoments and RunningCovariance."""

    def test_merge_identities_against_exact_two_pass_reference(self) -> None:
        """Any split, order and tree gives the exact extremes and the moments."""
        rng = random.Random(26)
        datasets = {
            "offset": [1e9 + 6.0 * (rng.random() - 0.5) for _ in range(61)],
            "tiny": [1e-12 * (rng.random() - 0.5) for _ in range(40)],
            "mixed": [
                math.ldexp(rng.random() - 0.5, rng.randint(-8, 8)) for _ in range(53)
            ],
            "single": [2.5],
            "pair": [3.0, 3.0],
        }
        for name, xs in datasets.items():
            mean, m2 = _exact_moments(xs)
            for trial in range(40):
                with self.subTest(data=name, trial=trial):
                    pieces = rng.randint(1, 9)
                    ranges = _blocks(rng, len(xs), pieces)
                    accs = [RunningMoments(xs[a:b]) for a, b in ranges]
                    for merged in (
                        merge_tree(accs, RunningMoments.merge),
                        _tree(accs, rng),
                    ):
                        self.assertEqual(merged.count, len(xs))
                        self.assertEqual(merged.minimum.hex(), min(xs).hex())
                        self.assertEqual(merged.maximum.hex(), max(xs).hex())
                        self.assertTrue(merged.extremes_known)
                        self.assertLessEqual(
                            abs(Fraction(merged.mean) - mean),
                            Fraction(1, 10**13) * Fraction(max(abs(x) for x in xs)),
                        )
                        self.assertLessEqual(
                            abs(Fraction(merged.sum_of_squared_deviations) - m2),
                            Fraction(1, 10**9) * m2,
                        )

    def test_extremes_are_bit_identical_for_every_partition(self) -> None:
        """The extremes carry no rounding, so all merge trees agree to the bit."""
        rng = random.Random(27)
        xs = [math.ldexp(rng.random() - 0.5, rng.randint(-30, 30)) for _ in range(80)]
        seen = set()
        for _ in range(60):
            ranges = _blocks(rng, len(xs), rng.randint(1, 12))
            acc = _tree([RunningMoments(xs[a:b]) for a, b in ranges], rng)
            seen.add((acc.minimum.hex(), acc.maximum.hex()))
        self.assertEqual(seen, {(min(xs).hex(), max(xs).hex())})

    def test_covariance_extremes_and_comoments_against_exact_reference(self) -> None:
        """Per-coordinate extremes are exact and the co-moments match two passes."""
        rng = random.Random(28)
        rows = [
            (1e9 + rng.random(), rng.random() - 0.5, math.ldexp(rng.random(), -5))
            for _ in range(47)
        ]
        columns = [[row[j] for row in rows] for j in range(3)]
        means = [_exact_moments(c)[0] for c in columns]
        for trial in range(30):
            ranges = _blocks(rng, len(rows), rng.randint(1, 8))
            accs = []
            for a, b in ranges:
                acc = RunningCovariance(3)
                acc.extend(rows[a:b])
                accs.append(acc)
            merged = _tree(accs, rng)
            self.assertEqual(merged.count, len(rows))
            self.assertTrue(merged.extremes_known)
            self.assertEqual(
                [v.hex() for v in merged.minimum], [min(c).hex() for c in columns]
            )
            self.assertEqual(
                [v.hex() for v in merged.maximum], [max(c).hex() for c in columns]
            )
            for j in range(3):
                for k in range(3):
                    exact = sum(
                        (
                            (Fraction(columns[j][i]) - means[j])
                            * (Fraction(columns[k][i]) - means[k])
                            for i in range(len(rows))
                        ),
                        Fraction(0),
                    )
                    got = merged.covariance(j, k) * len(rows)
                    self.assertLessEqual(
                        abs(Fraction(got) - exact),
                        Fraction(1, 10**8) * abs(exact) + Fraction(1, 10**18),
                        (trial, j, k),
                    )

    def test_empty_single_and_signed_zero(self) -> None:
        """Empty accumulators refuse the extremes; -0.0 sorts below +0.0."""
        empty = RunningMoments()
        self.assertTrue(empty.extremes_known)
        for prop in ("minimum", "maximum"):
            with self.assertRaises(ValueError):
                getattr(empty, prop)
        with self.assertRaises(ValueError):
            _ = RunningCovariance(2).minimum
        one = RunningMoments([4.5])
        self.assertEqual((one.minimum, one.maximum), (4.5, 4.5))
        merged = RunningMoments().merge(one).merge(RunningMoments())
        self.assertEqual((merged.minimum, merged.maximum), (4.5, 4.5))
        for order in ([0.0, -0.0], [-0.0, 0.0]):
            acc = RunningMoments(order)
            self.assertEqual(math.copysign(1.0, acc.minimum), -1.0)
            self.assertEqual(math.copysign(1.0, acc.maximum), 1.0)
            both = RunningMoments([order[0]]).merge(RunningMoments([order[1]]))
            self.assertEqual(math.copysign(1.0, both.minimum), -1.0)
            self.assertEqual(math.copysign(1.0, both.maximum), 1.0)
        cov = RunningCovariance(2)
        cov.extend([(0.0, -0.0), (-0.0, 0.0)])
        self.assertEqual([math.copysign(1.0, v) for v in cov.minimum], [-1.0, -1.0])
        self.assertEqual([math.copysign(1.0, v) for v in cov.maximum], [1.0, 1.0])

    def test_integers_and_non_finite_policy(self) -> None:
        """Integers enter as floats; excluded values never touch the extremes."""
        acc = RunningMoments([3, -4, 10], nonfinite="count")
        acc.extend([math.nan, math.inf, -math.inf, 5.0])
        self.assertEqual((acc.minimum, acc.maximum), (-4.0, 10.0))
        self.assertEqual(acc.nonfinite_counts.total, 3)
        only_bad = RunningMoments([math.nan, math.inf], nonfinite="count")
        self.assertEqual(only_bad.count, 0)
        with self.assertRaises(ValueError):
            _ = only_bad.minimum
        other = RunningMoments([-9.0, math.nan], nonfinite="count")
        total = acc.merge(other)
        self.assertEqual((total.minimum, total.maximum), (-9.0, 10.0))
        self.assertEqual(total.nonfinite_counts.total, 4)
        with self.assertRaises(ValueError):
            RunningMoments().push(math.nan)

    def test_existing_outputs_are_bit_identical_to_the_base(self) -> None:
        """A battery of existing-call outputs has the digest of the base module."""
        import uncertis.stats.descriptive.streaming as streaming

        self.assertEqual(_battery(streaming), BASE_DIGEST)

    def test_state_written_by_the_base_restores_with_unknown_extremes(self) -> None:
        """Base pickles load; moments are exact; the extremes are unknown."""
        loaded = {k: pickle.loads(bytes.fromhex(v)) for k, v in _BASE_PICKLES.items()}  # noqa: S301
        fresh = RunningMoments(MOMENTS_DATA)
        old = loaded["moments"]
        self.assertFalse(old.extremes_known)
        self.assertTrue(fresh.extremes_known)
        for field in ("count", "mean", "sum_of_squared_deviations"):
            self.assertEqual(getattr(old, field), getattr(fresh, field))
        for prop in ("minimum", "maximum"):
            with self.assertRaises(ValueError) as ctx:
                getattr(old, prop)
            self.assertIn("unknown", str(ctx.exception))
        self.assertEqual(old.to_state(), _without_extremes(fresh.to_state()))
        counted = loaded["moments_count"]
        ref = RunningMoments([1.0, math.nan, 3.0, math.inf, -2.5], nonfinite="count")
        self.assertEqual(counted.to_state(), _without_extremes(ref.to_state()))
        self.assertEqual(counted.nonfinite_counts.total, 2)
        # Updating keeps the moments bit-identical and the extremes unknown.
        for more in ([9.5], [-1.0, 2.0, 2.0]):
            old.extend(more)
            fresh.extend(more)
            self.assertEqual(old.to_state(), _without_extremes(fresh.to_state()))
        self.assertFalse(old.extremes_known)
        # Merging with a known accumulator makes the result unknown, in both orders.
        for result in (old.merge(fresh), fresh.merge(old)):
            self.assertFalse(result.extremes_known)
            self.assertEqual(result.count, old.count + fresh.count)
        self.assertTrue(old.merge(RunningMoments()).extremes_known is False)
        self.assertTrue(RunningMoments().merge(old).extremes_known is False)
        restored = RunningMoments.from_state(_roundtrip(old.to_state()))
        self.assertFalse(restored.extremes_known)
        self.assertEqual(restored.to_state(), old.to_state())
        # The empty base state restores as an ordinary empty accumulator.
        empty = loaded["empty_moments"]
        self.assertTrue(empty.extremes_known)
        empty.push(2.0)
        self.assertEqual((empty.minimum, empty.maximum), (2.0, 2.0))
        # Covariance.
        cov = loaded["covariance"]
        ref_cov = RunningCovariance(2)
        ref_cov.extend(COVARIANCE_DATA)
        self.assertFalse(cov.extremes_known)
        self.assertEqual(cov.covariance_matrix(), ref_cov.covariance_matrix())
        self.assertEqual(cov.mean, ref_cov.mean)
        with self.assertRaises(ValueError):
            _ = cov.minimum
        cov.push((3.0, 3.0))
        ref_cov.push((3.0, 3.0))
        self.assertEqual(cov.covariance_matrix(), ref_cov.covariance_matrix())
        self.assertFalse(cov.extremes_known)
        self.assertFalse(cov.merge(ref_cov).extremes_known)
        self.assertEqual(RunningCovariance.from_state(cov.to_state()).count, 5)

    def test_copy_and_pickle_of_the_new_version_keep_the_extremes(self) -> None:
        """Copies and pickles written now carry the extremes."""
        acc = RunningMoments([2.0, -1.0, 5.0])
        cov = RunningCovariance(2)
        cov.extend(COVARIANCE_DATA)
        for obj in (acc, cov):
            for clone in (
                copy.copy(obj),
                copy.deepcopy(obj),
                pickle.loads(pickle.dumps(obj)),  # noqa: S301
            ):
                self.assertTrue(clone.extremes_known)
                self.assertEqual(clone.to_state(), obj.to_state())
        self.assertEqual((acc.minimum, acc.maximum), (-1.0, 5.0))


class _Replace:
    """Marks a mutation that replaces the whole state by ``value``."""

    def __init__(self, value: Any) -> None:
        """Keep the replacement."""
        self.value = value


class _StateCase(unittest.TestCase):
    """Helpers for tables of malformed states."""

    def assert_refused(
        self, cls: Any, state: Any, *fragments: str, label: str = ""
    ) -> None:
        """Require ``AccumulatorStateError`` whose message has each fragment."""
        with self.assertRaises(AccumulatorStateError, msg=label) as ctx:
            cls.from_state(state)
        for fragment in fragments:
            self.assertIn(fragment, str(ctx.exception), label)

    def run_cases(
        self,
        cls: Any,
        base: dict[str, Any],
        cases: list[tuple[str, Callable[[dict[str, Any]], Any], tuple[str, ...]]],
    ) -> None:
        """Mutate a good state in each way and check the refusal text."""
        self.assertIsInstance(cls.from_state(copy.deepcopy(base)), cls)
        for label, mutate, fragments in cases:
            state = copy.deepcopy(base)
            replaced = mutate(state)
            if isinstance(replaced, _Replace):
                state = replaced.value
            self.assert_refused(cls, state, *fragments, label=label)


def _hx(x: float) -> str:
    """Return the hexadecimal text of a float."""
    return x.hex()


def _header_cases(
    other_type: str,
) -> list[tuple[str, Callable[[dict[str, Any]], Any], tuple[str, ...]]]:
    """Return refusal cases common to every state: shape, type tag, version."""

    def drop(key: str) -> Callable[[dict[str, Any]], None]:
        """Return a mutation deleting ``key``."""
        return lambda s: s.pop(key)

    def put(key: str, value: Any) -> Callable[[dict[str, Any]], None]:
        """Return a mutation setting ``key``."""
        return lambda s: s.__setitem__(key, value)

    return [
        ("list state", lambda s: _Replace([]), ("state must be a mapping",)),
        ("none state", lambda s: _Replace(None), ("state must be a mapping",)),
        ("string state", lambda s: _Replace("{}"), ("state must be a mapping",)),
        ("other type", put("type", other_type), ("'type'",)),
        ("no type", drop("type"), ("'type'",)),
        ("version 2", put("schema_version", 2), ("'schema_version'",)),
        ("version 0", put("schema_version", 0), ("'schema_version'",)),
        ("version text", put("schema_version", "1"), ("'schema_version'",)),
        ("version bool", put("schema_version", True), ("'schema_version'",)),
        ("version float", put("schema_version", 1.0), ("'schema_version'",)),
        ("no version", drop("schema_version"), ("'schema_version'",)),
        ("extra field", put("surprise", 1), ("'surprise'",)),
    ]


class MomentStateTests(_StateCase):
    """Versioned JSON state of RunningMoments."""

    def setUp(self) -> None:
        """Build a good state with extremes and one under the count policy."""
        rng = random.Random(31)
        self.xs = [1e9 + rng.random() for _ in range(25)]
        self.good = RunningMoments(self.xs).to_state()
        self.counted = RunningMoments(
            [*self.xs, math.nan, math.inf], nonfinite="count"
        ).to_state()

    def test_state_is_plain_json_with_exact_hex_floats(self) -> None:
        """The state is plain JSON; floats are float.hex strings; no pickle."""
        self.assertTrue(_plain_json(self.good))
        self.assertEqual(self.good["schema_version"], 1)
        self.assertEqual(self.good["type"], "RunningMoments")
        self.assertEqual(self.good["count"], 25)
        self.assertEqual(self.good["minimum"], min(self.xs).hex())
        self.assertEqual(self.good["maximum"], max(self.xs).hex())
        self.assertEqual(self.good["shift"], self.xs[0].hex())
        self.assertEqual(
            self.counted["excluded"],
            {"nan": 1, "positive_infinity": 1, "negative_infinity": 0},
        )
        self.assertEqual(_roundtrip(self.good), self.good)

    def test_round_trip_and_bit_identical_continuation(self) -> None:
        """A restored accumulator updated later equals one never saved."""
        rng = random.Random(32)
        for policy in ("raise", "count"):
            for cut in (0, 1, 2, 9, 24, 25):
                with self.subTest(policy=policy, cut=cut):
                    stream = [
                        math.ldexp(rng.random() - 0.5, rng.randint(-5, 5)) * 1e6
                        for _ in range(60)
                    ]
                    if policy == "count":
                        stream[7] = math.nan
                        stream[40] = -math.inf
                    never = RunningMoments(stream[:cut], nonfinite=policy)
                    saved = RunningMoments.from_state(_roundtrip(never.to_state()))
                    self.assertEqual(saved.to_state(), never.to_state())
                    never.extend(stream[cut:])
                    saved.extend(stream[cut:])
                    self.assertEqual(saved.to_state(), never.to_state())
                    self.assertEqual(repr(saved), repr(never))
                    tail = RunningMoments(stream[cut:], nonfinite=policy)
                    again = RunningMoments.from_state(
                        _roundtrip(never.to_state())
                    ).merge(RunningMoments.from_state(_roundtrip(tail.to_state())))
                    self.assertEqual(again.to_state(), never.merge(tail).to_state())

    def test_hex_text_is_exact_for_hard_floats(self) -> None:
        """Signed zero, subnormals, the largest double and 0.1 survive."""
        for value in (0.0, -0.0, 5e-324, -5e-324, 1.7976931348623157e308, 0.1, -1e-300):
            acc = RunningMoments([value])
            back = RunningMoments.from_state(_roundtrip(acc.to_state()))
            self.assertEqual(back.minimum.hex(), value.hex())
            self.assertEqual(back.to_state(), acc.to_state())

    def test_empty_accumulator_round_trips(self) -> None:
        """An empty state has null extremes and restores to an empty one."""
        for policy in ("raise", "count"):
            empty = RunningMoments(nonfinite=policy)
            state = empty.to_state()
            self.assertIsNone(state["minimum"])
            back = RunningMoments.from_state(_roundtrip(state))
            self.assertEqual(back.count, 0)
            self.assertEqual(back.nonfinite_policy, policy)
            back.push(3.0)
            self.assertEqual((back.minimum, back.maximum), (3.0, 3.0))

    def test_malformed_states_name_the_field(self) -> None:
        """Wrong type, version, shape and impossible values are refused."""
        g = self.good

        def put(key: str, value: Any) -> Callable[[dict[str, Any]], None]:
            """Return a mutation setting ``key``."""
            return lambda s: s.__setitem__(key, value)

        def excluded(key: str, value: Any) -> Callable[[dict[str, Any]], None]:
            """Return a mutation of one exclusion count."""
            return lambda s: s["excluded"].__setitem__(key, value)

        shift = float.fromhex(g["shift"])
        cases = [
            *_header_cases("RunningCovariance"),
            ("missing count", lambda s: s.pop("count"), ("'count'",)),
            ("negative count", put("count", -1), ("'count'",)),
            ("float count", put("count", 25.0), ("'count'",)),
            ("bool count", put("count", True), ("'count'",)),
            ("text count", put("count", "25"), ("'count'",)),
            ("decimal float text", put("m2", "1.5"), ("'m2'", "hexadecimal")),
            ("float number", put("mean", 1.5), ("'mean'", "hexadecimal")),
            ("nan text", put("shift", "nan"), ("'shift'",)),
            ("inf text", put("count", "inf"), ("'count'",)),
            ("upper-case hex", put("mean", "0X1.8P+1"), ("'mean'",)),
            ("short hex", put("mean", "0x1p+1"), ("'mean'",)),
            ("negative m2", put("m2", _hx(-1.0)), ("'m2'", "non-negative")),
            (
                "unknown policy",
                put("nonfinite_policy", "drop"),
                ("'nonfinite_policy'",),
            ),
            ("exclusions under raise", excluded("nan", 2), ("'excluded'", "raise")),
            ("negative exclusion", excluded("nan", -1), ("'nan'",)),
            (
                "missing exclusion",
                lambda s: s["excluded"].pop("nan"),
                ("'excluded'", "nan"),
            ),
            ("excluded not a mapping", put("excluded", 3), ("'excluded'", "mapping")),
            ("one extreme null", put("maximum", None), ("'maximum'", "null")),
            ("min above max", put("minimum", _hx(max(self.xs) + 1.0)), ("'minimum'",)),
            (
                "min above first",
                put("minimum", _hx(shift + 0.0009765625)),
                ("'minimum'",),
            ),
            (
                "max below first",
                lambda s: s.update(
                    minimum=_hx(shift - 0.00390625), maximum=_hx(shift - 0.0009765625)
                ),
                ("'maximum'", "first observation"),
            ),
            ("mean outside", put("mean", _hx(1000.0)), ("'mean'", "outside")),
            (
                "m2 above bound",
                lambda s: s.update(m2=_hx(1e6), m4=_hx(1e12)),
                ("'m2'", "allow"),
            ),
            (
                "nonzero state with count 0",
                lambda s: s.update(count=0),
                ("empty",),
            ),
            (
                "single value with moments",
                lambda s: s.update(count=1),
                ("one observation",),
            ),
            (
                "empty with extremes",
                lambda s: s.update(
                    count=0,
                    shift=_hx(0.0),
                    mean=_hx(0.0),
                    m2=_hx(0.0),
                    m3=_hx(0.0),
                    m4=_hx(0.0),
                ),
                ("'minimum'", "empty"),
            ),
        ]
        self.run_cases(RunningMoments, g, cases)
        self.assertIsInstance(RunningMoments.from_state(self.counted), RunningMoments)
        self.assert_refused(
            RunningMoments, {**self.counted, "excluded": {"nan": 1}}, "'excluded'"
        )

    def test_state_with_a_negative_second_moment_is_refused(self) -> None:
        """The negative centred second moment named by the task is refused."""
        state = copy.deepcopy(self.good)
        state["m2"] = (-1e-3).hex()
        self.assert_refused(RunningMoments, state, "'m2'", "non-negative")
        state = _without_extremes(self.good)
        state["m2"] = (-1e-3).hex()
        self.assert_refused(RunningMoments, state, "'m2'")

    def test_every_state_reachable_by_the_class_restores(self) -> None:
        """No state that pushes and merges produce is refused (random search)."""
        rng = random.Random(33)
        for trial in range(120):
            n = rng.choice([1, 2, 3, 5, 30])
            scale = rng.choice([1.0, 1e-9, 1e12])
            offset = rng.choice([0.0, 1e9, -3e6])
            data = [offset + scale * (rng.random() - 0.5) for _ in range(n)]
            if trial % 7 == 0:
                data = [data[0]] * n
            ranges = _blocks(rng, n, rng.randint(1, 4))
            acc = _tree([RunningMoments(data[a:b]) for a, b in ranges], rng)
            back = RunningMoments.from_state(_roundtrip(acc.to_state()))
            self.assertEqual(back.to_state(), acc.to_state(), trial)


class OtherStateTests(_StateCase):
    """Versioned JSON state of the other mergeable accumulators."""

    def test_weighted_round_trip_and_continuation(self) -> None:
        """Weighted moments restore exactly and continue identically."""
        rng = random.Random(34)
        pairs = [
            (1e9 + rng.random(), rng.random() * (0.0 if i % 5 == 0 else 3.0))
            for i in range(50)
        ]
        for policy in ("raise", "count"):
            data = list(pairs)
            if policy == "count":
                data[3] = (math.nan, 1.0)
                data[20] = (1.0, math.inf)
            for cut in (0, 1, 7, 49):
                never = WeightedRunningMoments(data[:cut], nonfinite=policy)
                saved = WeightedRunningMoments.from_state(_roundtrip(never.to_state()))
                self.assertEqual(saved.to_state(), never.to_state())
                for value, weight in data[cut:]:
                    never.push(value, weight)
                    saved.push(value, weight)
                self.assertEqual(saved.to_state(), never.to_state())
                self.assertEqual(repr(saved), repr(never))
        good = WeightedRunningMoments(pairs).to_state()
        self.assertTrue(_plain_json(good))
        weight = float.fromhex(good["total_weight"])
        cases = [
            *_header_cases("RunningMoments"),
            ("negative count", lambda s: s.update(count=-2), ("'count'",)),
            ("negative s", lambda s: s.update(s=_hx(-1.0)), ("'s'", "non-negative")),
            (
                "negative weight",
                lambda s: s.update(total_weight=_hx(-1.0)),
                ("'total_weight'",),
            ),
            (
                "squares above square of total",
                lambda s: s.update(total_squared_weight=_hx(2.0 * weight * weight)),
                ("'total_squared_weight'", "squared"),
            ),
            ("count zero with weight", lambda s: s.update(count=0), ("'count'",)),
            (
                "moments with zero weight",
                lambda s: s.update(
                    total_weight=_hx(0.0), total_squared_weight=_hx(0.0)
                ),
                ("when total_weight is 0.0",),
            ),
            ("decimal text", lambda s: s.update(mean="2.5"), ("'mean'",)),
            (
                "exclusions under raise",
                lambda s: s["excluded"].update(nan=1),
                ("'excluded'",),
            ),
        ]
        self.run_cases(WeightedRunningMoments, good, cases)

    def test_covariance_round_trip_and_continuation(self) -> None:
        """Covariance restores exactly, extremes included, and continues."""
        rng = random.Random(35)
        rows = [
            (1e9 + rng.random(), rng.random() - 0.5, math.ldexp(rng.random(), -3))
            for _ in range(40)
        ]
        for cut in (0, 1, 2, 17, 40):
            never = RunningCovariance(3)
            never.extend(rows[:cut])
            saved = RunningCovariance.from_state(_roundtrip(never.to_state()))
            self.assertEqual(saved.to_state(), never.to_state())
            never.extend(rows[cut:])
            saved.extend(rows[cut:])
            self.assertEqual(saved.to_state(), never.to_state())
            tail = RunningCovariance(3)
            tail.extend(rows[cut:])
            both = RunningCovariance.from_state(_roundtrip(never.to_state()))
            self.assertEqual(both.merge(tail).to_state(), never.merge(tail).to_state())
        full = RunningCovariance(3)
        full.extend(rows)
        good = full.to_state()
        self.assertTrue(_plain_json(good))
        shift0 = float.fromhex(good["shift"][0])
        cases = [
            *_header_cases("RunningMoments"),
            ("dimension zero", lambda s: s.update(dimension=0), ("'dimension'",)),
            (
                "dimension mismatch",
                lambda s: s.update(dimension=2),
                ("'shift'", "entries"),
            ),
            ("negative count", lambda s: s.update(count=-1), ("'count'",)),
            ("short mean", lambda s: s["mean"].pop(), ("'mean'", "entries")),
            ("mean not a list", lambda s: s.update(mean="abc"), ("'mean'", "list")),
            (
                "bad entry",
                lambda s: s["shift"].__setitem__(1, "1.5"),
                ("'shift'", "[1]"),
            ),
            ("short row", lambda s: s["comoment"][1].pop(), ("'comoment'", "row 1")),
            (
                "row not a list",
                lambda s: s["comoment"].__setitem__(0, 5),
                ("'comoment'", "row 0"),
            ),
            (
                "asymmetric",
                lambda s: s["comoment"][0].__setitem__(
                    1, _hx(float.fromhex(s["comoment"][0][1]) + 1.0)
                ),
                ("'comoment'", "symmetric"),
            ),
            (
                "negative diagonal",
                lambda s: s["comoment"][2].__setitem__(2, _hx(-1.0)),
                ("'comoment'", "diagonal"),
            ),
            (
                "cauchy-schwarz",
                lambda s: (
                    (
                        s["comoment"][0].__setitem__(1, _hx(1e12)),
                        s["comoment"][1].__setitem__(0, _hx(1e12)),
                    )
                    and None
                ),
                ("'comoment'", "Cauchy-Schwarz"),
            ),
            (
                "one extreme null",
                lambda s: s.update(maximum=None),
                ("'maximum'", "null"),
            ),
            (
                "extreme above first",
                lambda s: s["minimum"].__setitem__(0, _hx(shift0 + 1.0)),
                ("'minimum'", "coordinate 0"),
            ),
            (
                "extremes wrong length",
                lambda s: s["maximum"].pop(),
                ("'maximum'", "entries"),
            ),
            ("empty with moments", lambda s: s.update(count=0), ("empty",)),
        ]
        self.run_cases(RunningCovariance, good, cases)
        empty = RunningCovariance(2)
        back = RunningCovariance.from_state(_roundtrip(empty.to_state()))
        self.assertEqual(back.count, 0)
        back.push((1.0, 2.0))
        self.assertEqual(back.minimum, (1.0, 2.0))

    def test_exceedance_round_trip(self) -> None:
        """The counter restores with and without a threshold."""
        for threshold in (None, 0.25, -0.0):
            counter = ExceedanceCounter(threshold)
            data: list[Any] = (
                [True, False, True] if threshold is None else [0.1, 0.5, 0.3, 0.2]
            )
            counter.extend(data)
            back = ExceedanceCounter.from_state(_roundtrip(counter.to_state()))
            self.assertEqual(back.to_state(), counter.to_state())
            self.assertEqual(
                (back.trials, back.events), (counter.trials, counter.events)
            )
            back.push(True if threshold is None else 0.9)
            counter.push(True if threshold is None else 0.9)
            self.assertEqual(back.to_state(), counter.to_state())
            self.assertEqual(back.wilson_interval(), counter.wilson_interval())
        good = ExceedanceCounter(0.5)
        good.extend([0.1, 0.9, 0.8])
        cases = [
            *_header_cases("RunningMoments"),
            (
                "events above trials",
                lambda s: s.update(events=4),
                ("'events'", "trials"),
            ),
            ("negative trials", lambda s: s.update(trials=-1), ("'trials'",)),
            ("float events", lambda s: s.update(events=1.0), ("'events'",)),
            ("bad threshold", lambda s: s.update(threshold="0.5"), ("'threshold'",)),
            ("nan threshold", lambda s: s.update(threshold="nan"), ("'threshold'",)),
        ]
        self.run_cases(ExceedanceCounter, good.to_state(), cases)

    def test_log_weight_round_trip_and_continuation(self) -> None:
        """Log-weight sums restore exactly, shifts and zeros included."""
        rng = random.Random(36)
        data = [rng.uniform(-900.0, 900.0) for _ in range(60)]
        data[5] = -math.inf
        data[30] = -math.inf
        data[44] = math.nan
        for policy in ("raise", "count"):
            stream = [v for v in data if policy == "count" or not math.isnan(v)]
            for cut in (0, 1, 2, 5, 33, len(stream)):
                never = LogWeightAccumulator(stream[:cut], nonfinite=policy)
                saved = LogWeightAccumulator.from_state(_roundtrip(never.to_state()))
                self.assertEqual(saved.to_state(), never.to_state())
                never.extend(stream[cut:])
                saved.extend(stream[cut:])
                self.assertEqual(saved.to_state(), never.to_state())
                self.assertEqual(repr(saved), repr(never))
        full = LogWeightAccumulator(data, nonfinite="count")
        good = full.to_state()
        self.assertTrue(_plain_json(good))
        positives = full.positive_count
        cases = [
            *_header_cases("RunningMoments"),
            ("negative count", lambda s: s.update(count=-1), ("'count'",)),
            ("zeros above count", lambda s: s.update(zero_count=99), ("'zero_count'",)),
            (
                "sum below one",
                lambda s: s.update(shifted_sum=_hx(0.5)),
                ("'shifted_sum'",),
            ),
            (
                "sum above positives",
                lambda s: s.update(shifted_sum=_hx(positives + 5.0)),
                ("'shifted_sum'",),
            ),
            (
                "squares above sum",
                lambda s: s.update(shifted_sum_squares=_hx(positives + 3.0)),
                ("'shifted_sum_squares'",),
            ),
            (
                "ess above n",
                lambda s: s.update(
                    shifted_sum=_hx(3.0),
                    shifted_sum_squares=_hx(1.0),
                    count=3,
                    zero_count=0,
                ),
                ("effective sample size",),
            ),
            (
                "negative-infinity exclusion",
                lambda s: s["excluded"].update(negative_infinity=1),
                ("'excluded'", "zero weight"),
            ),
            (
                "nonzero sums without positive weights",
                lambda s: s.update(zero_count=s["count"]),
                ("'shift'",),
            ),
            (
                "exclusions under raise",
                lambda s: s.update(nonfinite_policy="raise"),
                ("'excluded'",),
            ),
            ("float text", lambda s: s.update(shift="3.5"), ("'shift'",)),
        ]
        self.run_cases(LogWeightAccumulator, good, cases)
        empty = LogWeightAccumulator.from_state(LogWeightAccumulator().to_state())
        self.assertEqual(empty.count, 0)
        zeros = LogWeightAccumulator([-math.inf, -math.inf])
        again = LogWeightAccumulator.from_state(_roundtrip(zeros.to_state()))
        self.assertEqual((again.count, again.zero_count), (2, 2))

    def test_every_reachable_state_restores(self) -> None:
        """No state that pushes and merges produce is refused (random search)."""
        rng = random.Random(38)
        for trial in range(100):
            n = rng.choice([1, 2, 3, 6, 40])
            scale = rng.choice([1.0, 1e-9, 1e12])
            offset = rng.choice([0.0, 1e9, -3e6])
            xs = [offset + scale * (rng.random() - 0.5) for _ in range(n)]
            if trial % 6 == 0:
                xs = [xs[0]] * n
            ws = [rng.random() * rng.choice([0.0, 1.0, 1e-3, 1e6]) for _ in range(n)]
            ranges = _blocks(rng, n, rng.randint(1, 4))
            rows = [(x, math.ldexp(x - offset, 2), rng.random()) for x in xs]
            weighted, cov, logw = [], [], []
            for a, b in ranges:
                weighted.append(
                    WeightedRunningMoments(list(zip(xs[a:b], ws[a:b], strict=True)))
                )
                c = RunningCovariance(3)
                c.extend(rows[a:b])
                cov.append(c)
                logw.append(
                    LogWeightAccumulator(
                        [900.0 * (x - offset) / (scale or 1.0) for x in xs[a:b]]
                    )
                )
            for accs in (weighted, cov, logw):
                acc = _tree(accs, rng)
                back = type(acc).from_state(_roundtrip(acc.to_state()))
                self.assertEqual(back.to_state(), acc.to_state(), (trial, type(acc)))

    def test_overflowed_states_are_written_and_restored(self) -> None:
        """A sum that overflowed to infinity restores as inf (review fix D2).

        The accumulator now keeps its sums scaled, so this stream no longer
        overflows: its state carries finite sums and a scale exponent. A
        state with an ``inf`` text, as written before that change, still
        loads and is written back unchanged.
        """
        acc = RunningMoments([1e300, -1e300, 5.0])
        state = acc.to_state()
        self.assertTrue(math.isfinite(float.fromhex(state["m2"])))
        self.assertTrue(math.isfinite(float.fromhex(state["m4"])))
        self.assertGreater(state["scale_exponent"], 0)
        back = RunningMoments.from_state(_roundtrip(state))
        self.assertEqual(back.to_state(), state)
        self.assertEqual(back.standard_deviation(), acc.standard_deviation())
        legacy = {**RunningMoments([1.0, 2.0]).to_state(), "m2": "inf", "m4": "inf"}
        restored = RunningMoments.from_state(_roundtrip(legacy))
        self.assertEqual(restored.to_state(), legacy)
        wide = RunningMoments([1e60, -1e60, 5.0])
        self.assertEqual(
            RunningMoments.from_state(_roundtrip(wide.to_state())).to_state(),
            wide.to_state(),
        )

    def test_states_of_different_types_are_not_interchangeable(self) -> None:
        """Every from_state refuses the state of every other class."""
        samples: dict[str, Any] = {
            RunningMoments: RunningMoments([1.0, 2.0]),
            WeightedRunningMoments: WeightedRunningMoments([(1.0, 1.0)]),
            ExceedanceCounter: ExceedanceCounter(),
            LogWeightAccumulator: LogWeightAccumulator([0.5]),
            ModelCallCounter: ModelCallCounter(("A",)),
        }
        cov = RunningCovariance(2)
        cov.push((1.0, 2.0))
        samples[RunningCovariance] = cov
        for cls_a in samples:
            for cls_b, obj in samples.items():
                if cls_a is cls_b:
                    continue
                with self.assertRaises(AccumulatorStateError):
                    cls_a.from_state(obj.to_state())  # type: ignore[attr-defined]


class ModelCallCounterTests(_StateCase):
    """Calls, successes, failures by class and non-finite results."""

    def test_identity_and_exact_merge_against_an_independent_tally(self) -> None:
        """Counts agree with a tally written here and add exactly under merge."""
        rng = random.Random(37)
        names = ("ConvergenceError", "TimeoutError")
        outcomes = ["ok", "nan", "inf", "-inf", *names, "undeclared"]
        stream = [rng.choice(outcomes) for _ in range(500)]
        tally = Counter(stream)

        def apply(counter: ModelCallCounter, kind: str) -> None:
            """Record one outcome through the matching method."""
            if kind == "ok":
                counter.record_success()
            elif kind in ("nan", "inf", "-inf"):
                counter.record_nonfinite(float(kind))
            else:
                counter.record_failure(kind)

        counters = []
        for a, b in _blocks(rng, len(stream), 7):
            counter = ModelCallCounter(names)
            for kind in stream[a:b]:
                apply(counter, kind)
            self.assertEqual(
                counter.calls,
                counter.successes + counter.failures + counter.nonfinite_counts.total,
            )
            counters.append(counter)
        for merged in (
            merge_tree(counters, ModelCallCounter.merge),
            _tree(counters, rng),
            counters[0].merge(merge_tree(counters[1:], ModelCallCounter.merge)),
        ):
            self.assertEqual(merged.calls, 500)
            self.assertEqual(merged.successes, tally["ok"])
            self.assertEqual(merged.nonfinite_counts.nan, tally["nan"])
            self.assertEqual(merged.nonfinite_counts.positive_infinity, tally["inf"])
            self.assertEqual(merged.nonfinite_counts.negative_infinity, tally["-inf"])
            self.assertEqual(
                merged.failure_counts,
                {k: tally[k] for k in (*names, "undeclared")},
            )
            self.assertEqual(
                merged.failures, sum(tally[k] for k in (*names, "undeclared"))
            )
        self.assertEqual(
            merge_tree(counters, ModelCallCounter.merge).to_state(),
            counters[0]
            .merge(merge_tree(counters[1:], ModelCallCounter.merge))
            .to_state(),
        )

    def test_evaluate_counts_every_outcome(self) -> None:
        """A model that fails, returns NaN or succeeds is counted in full."""
        counter = ModelCallCounter(("ValueError", "ZeroDivisionError"))

        def model(x: float) -> float:
            """Fail or return a value depending on the input."""
            if x == 0.0:
                raise ZeroDivisionError("zero")
            if x < 0.0:
                raise ValueError("negative")
            if x > 100.0:
                return math.inf
            if x > 50.0:
                raise KeyError("undeclared")
            return 1.0 / x

        catch = (ValueError, ZeroDivisionError)
        self.assertEqual(counter.evaluate(model, 4.0, catch=catch), 0.25)
        self.assertIsNone(counter.evaluate(model, 0.0, catch=catch))
        self.assertIsNone(counter.evaluate(model, -1.0, catch=catch))
        self.assertEqual(counter.evaluate(model, 1e3, catch=catch), math.inf)
        with self.assertRaises(KeyError):
            counter.evaluate(model, 60.0, catch=catch)
        self.assertEqual(counter.calls, 5)
        self.assertEqual(counter.successes, 1)
        self.assertEqual(
            counter.failure_counts,
            {"ValueError": 1, "ZeroDivisionError": 1, "undeclared": 1},
        )
        self.assertEqual(counter.nonfinite_counts.positive_infinity, 1)
        with self.assertRaises(ValueError) as ctx:
            counter.require_all_succeeded()
        self.assertIn("3 failed", str(ctx.exception))
        self.assertIn("1 non-finite", str(ctx.exception))
        self.assertIn("calls=5", repr(counter))

        # A subclass of a declared class is counted under the declared name.
        class Special(ValueError):
            """A subclass of a declared failure class."""

        def raises_special() -> float:
            """Raise the subclass."""
            raise Special("special")

        self.assertIsNone(counter.evaluate(raises_special, catch=catch))
        self.assertEqual(counter.failure_counts["ValueError"], 2)
        # A non-real result is counted as undeclared and raised.
        with self.assertRaises(TypeError):
            counter.evaluate(lambda: "text")
        self.assertEqual(counter.failure_counts["undeclared"], 2)
        # A BaseException ends the call: counted as undeclared, raised again.
        calls_before = counter.calls

        def interrupt() -> float:
            """Raise an interrupt."""
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            counter.evaluate(interrupt, catch=catch)
        self.assertEqual(counter.calls, calls_before + 1)
        self.assertEqual(counter.failure_counts["undeclared"], 3)

    def test_refusals(self) -> None:
        """Bad declarations, undeclared classes and mismatched merges raise."""
        with self.assertRaises(ValueError):
            ModelCallCounter(("A", "A"))
        with self.assertRaises(ValueError):
            ModelCallCounter(("",))
        with self.assertRaises(ValueError):
            ModelCallCounter(("undeclared",))
        with self.assertRaises(TypeError):
            ModelCallCounter((3,))  # type: ignore[arg-type]
        counter = ModelCallCounter(("A",))
        with self.assertRaises(ValueError):
            counter.record_failure("B")
        self.assertEqual(counter.calls, 0)
        counter.record_failure("undeclared")
        with self.assertRaises(ValueError):
            counter.record_nonfinite(1.0)
        with self.assertRaises(TypeError):
            counter.record_nonfinite("x")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            counter.record(True)
        with self.assertRaises(ValueError):
            counter.evaluate(lambda: 1.0, catch=(KeyError,))
        with self.assertRaises(TypeError):
            counter.evaluate(lambda: 1.0, catch=(int,))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            counter.merge(ModelCallCounter(("B",)))
        with self.assertRaises(TypeError):
            counter.merge(RunningMoments())  # type: ignore[arg-type]
        self.assertEqual(counter.calls, 1)
        ModelCallCounter(("A",)).require_all_succeeded()
        self.assertIs(counter.record(1.5), True)
        self.assertIs(counter.record(math.nan), False)
        self.assertEqual(counter.nonfinite_counts.nan, 1)

    def test_state_round_trip_and_malformed_states(self) -> None:
        """The counter state restores exactly and refuses inconsistent counts."""
        counter = ModelCallCounter(("Beta", "Alpha"))
        counter.record_success()
        counter.record_success()
        counter.record_failure("Alpha")
        counter.record_failure("undeclared")
        counter.record_nonfinite(-math.inf)
        good = counter.to_state()
        self.assertTrue(_plain_json(good))
        self.assertEqual(good["failure_classes"], ["Alpha", "Beta"])
        self.assertEqual(good["calls"], 5)
        back = ModelCallCounter.from_state(_roundtrip(good))
        self.assertEqual(back.to_state(), good)
        back.record_failure("Beta")
        counter.record_failure("Beta")
        self.assertEqual(back.to_state(), counter.to_state())
        cases = [
            *_header_cases("RunningMoments"),
            ("calls mismatch", lambda s: s.update(calls=6), ("'calls'", "equal")),
            ("negative successes", lambda s: s.update(successes=-1), ("'successes'",)),
            (
                "missing class row",
                lambda s: s["failures"].pop("Alpha"),
                ("'failures'", "Alpha"),
            ),
            (
                "extra class row",
                lambda s: s["failures"].update(Gamma=0),
                ("'failures'", "Gamma"),
            ),
            (
                "negative failure",
                lambda s: s["failures"].update(Alpha=-1),
                ("'Alpha'",),
            ),
            (
                "unsorted classes",
                lambda s: s.update(failure_classes=["Beta", "Alpha"]),
                ("'failure_classes'", "sorted"),
            ),
            (
                "duplicate classes",
                lambda s: s.update(failure_classes=["Alpha", "Alpha"]),
                ("'failure_classes'",),
            ),
            (
                "reserved class",
                lambda s: s.update(failure_classes=["undeclared"]),
                ("'failure_classes'", "reserved"),
            ),
            (
                "non-string class",
                lambda s: s.update(failure_classes=[1]),
                ("'failure_classes'", "string"),
            ),
            (
                "classes not a list",
                lambda s: s.update(failure_classes="Alpha"),
                ("'failure_classes'", "list"),
            ),
            (
                "nonfinite missing key",
                lambda s: s["nonfinite"].pop("nan"),
                ("'nonfinite'", "nan"),
            ),
        ]
        self.run_cases(ModelCallCounter, good, cases)


class ExecutorResumeTests(unittest.TestCase):
    """Block states survive a cancelled run and a resume through the executor."""

    N = 8
    ROOT = 2026

    def _run(self, path: Path | None = None, **kw: Any) -> Any:
        """Run the toy study with this test's settings."""
        settings: dict[str, Any] = {
            "root_seed": self.ROOT,
            "combine": tasks.combine_states,
        }
        if path is not None:
            settings.update(
                checkpoint=path,
                config_digest="e26-v1",
                block_size=tasks.BLOCK,
                n_samples=self.N * tasks.BLOCK,
            )
        settings.update(kw)
        return run_blocks(tasks.moment_block, self.N, **settings)

    def _check_totals(self, run: Any, reference: Any) -> None:
        """Compare the reduced states and the restored totals bit for bit."""
        self.assertEqual(run.results, reference.results)
        self.assertEqual(run.reduced, reference.reduced)
        total = RunningMoments.from_state(run.reduced["moments"])
        calls = ModelCallCounter.from_state(run.reduced["calls"])
        self.assertEqual(calls.calls, self.N * tasks.BLOCK)
        self.assertEqual(
            calls.calls,
            calls.successes + calls.failures + calls.nonfinite_counts.total,
        )
        self.assertEqual(total.count, calls.successes)
        self.assertEqual(total.nonfinite_counts.total, calls.nonfinite_counts.total)
        self.assertGreater(calls.failures, 0)
        self.assertGreater(calls.nonfinite_counts.total, 0)
        # The same total from the persisted block states, merged in tree order.
        merged = merge_tree(
            [RunningMoments.from_state(r["moments"]) for r in run.results],
            RunningMoments.merge,
        )
        self.assertEqual(merged.to_state(), run.reduced["moments"])

    def test_cancelled_then_resumed_run_is_bit_identical_to_a_full_run(self) -> None:
        """Cancel after 3 blocks, resume from the stored states, same totals."""
        reference = self._run()
        for executor in ("serial", "thread"):
            with self.subTest(executor=executor), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "run.json"

                def finished(path: Path = path) -> int:
                    """Count the blocks stored in the manifest."""
                    return len(checkpoint_status(path).finished) if path.exists() else 0

                with self.assertRaises(BlockRunCancelled) as ctx:
                    self._run(
                        path,
                        executor=executor,
                        workers=1,
                        cancel=lambda f=finished: f() >= 3,
                    )
                done = ctx.exception.finished
                self.assertGreaterEqual(len(done), 3)
                self.assertLess(len(done), self.N)
                if executor == "serial":
                    self.assertEqual(done, (0, 1, 2))
                self.assertFalse(hasattr(ctx.exception, "reduced"))
                run = self._run(path, executor=executor, workers=1)
                self.assertEqual(run.resumed, done)
                self.assertEqual(
                    run.computed, tuple(i for i in range(self.N) if i not in done)
                )
                self._check_totals(run, reference)

    def test_process_pool_resume(self) -> None:
        """Two spawn workers, a cancelled run and a resume give the same totals."""
        reference = self._run()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.json"
            with self.assertRaises(BlockRunCancelled):
                self._run(
                    path,
                    executor="process",
                    workers=2,
                    max_in_flight=2,
                    cancel=lambda: (
                        path.exists() and len(checkpoint_status(path).finished) >= 2
                    ),
                )
            run = self._run(path, executor="process", workers=2)
            self.assertGreater(len(run.resumed), 0)
            self.assertEqual(sorted(run.resumed + run.computed), list(range(self.N)))
            self.assertEqual(set(run.resumed) & set(run.computed), set())
            self._check_totals(run, reference)


def _tree_merge(items: list[Any], rng: random.Random) -> Any:
    """Merge accumulators in a random binary tree of adjacent items."""
    return _tree(items, rng)


class ReviewFixTests(_StateCase):
    """Small magnitudes, overflowed sums, m4, counts, signed zeros, call loss."""

    def test_reviewer_reproducers_at_subnormal_scale_restore(self) -> None:
        """Two states that the class wrote at 1e-160 scale are accepted."""
        moments = RunningMoments(
            [
                1.356623905936926e-163,
                6.0553156302384505e-162,
                6.0553156302384505e-162,
                1.356623905936926e-163,
            ]
        )
        back = RunningMoments.from_state(_roundtrip(moments.to_state()))
        self.assertEqual(back.to_state(), moments.to_state())
        cov = RunningCovariance(2)
        cov.extend(
            [
                (1.2070693816273626e-160, 2.4141387632547252e-160),
                (9.028458054159237e-161, 1.8056916108318474e-160),
                (6.882482432658657e-162, 1.3764964865317313e-161),
            ]
        )
        again = RunningCovariance.from_state(_roundtrip(cov.to_state()))
        self.assertEqual(again.to_state(), cov.to_state())

    def test_random_search_over_all_magnitudes_never_refuses_a_written_state(
        self,
    ) -> None:
        """States of pushes and merges, 2**-1074 to 2**1000, all restore."""
        rng = random.Random(2612)
        for trial in range(1500):
            n = rng.choice([1, 2, 3, 4, 6, 12])
            e = rng.choice([-1074, -1060, -560, -540, -300, -100, 0, 100, 300, 1000])

            def draw(e: int = e) -> float:
                """Return a signed value near 2**e."""
                return rng.choice([-1, 1]) * math.ldexp(
                    rng.random(), e + rng.randint(-8, 8)
                )

            xs = [draw() for _ in range(n)]
            if trial % 7 == 0:
                xs = [rng.choice([0.0, -0.0, xs[0]]) for _ in xs]
            ranges = _blocks(rng, n, rng.randint(1, 4))
            rows = [(x, 2.0 * x, draw()) for x in xs]
            ws = [abs(draw()) if rng.random() < 0.8 else 0.0 for _ in xs]
            groups: list[tuple[Any, list[Any]]] = [
                (
                    RunningMoments,
                    [RunningMoments(xs[a:b]) for a, b in ranges],
                ),
                (
                    RunningMoments,
                    [RunningMoments(xs[a:b], nonfinite="count") for a, b in ranges],
                ),
                (
                    WeightedRunningMoments,
                    [
                        WeightedRunningMoments(list(zip(xs[a:b], ws[a:b], strict=True)))
                        for a, b in ranges
                    ],
                ),
            ]
            covs = []
            for a, b in ranges:
                c = RunningCovariance(3)
                c.extend(rows[a:b])
                covs.append(c)
            groups.append((RunningCovariance, covs))
            for cls, accs in groups:
                acc = _tree(accs, rng)
                back = cls.from_state(_roundtrip(acc.to_state()))
                self.assertEqual(back.to_state(), acc.to_state(), (trial, cls))

    def test_overflowed_sums_restore_and_a_combine_through_run_blocks_works(
        self,
    ) -> None:
        """Inf and nan texts round-trip; a state-restoring combine survives them."""
        for data in ([1e80, -1e80, 3.0], [1e100, 2e100], [1e300, -1e300, 5.0]):
            acc = RunningMoments(data)
            back = RunningMoments.from_state(_roundtrip(acc.to_state()))
            self.assertEqual(back.to_state(), acc.to_state())
        # The fourth sum of this stream overflowed before the sums were kept
        # scaled; it is finite now, and an ``inf`` text of an older state
        # still loads.
        acc = RunningMoments([1e80, -1e80, 3.0])
        self.assertTrue(math.isfinite(float.fromhex(acc.to_state()["m4"])))
        self.assertEqual(
            acc.variance(), RunningMoments.from_state(acc.to_state()).variance()
        )
        legacy = {**RunningMoments([1.0, 2.0]).to_state(), "m4": "inf"}
        self.assertEqual(
            RunningMoments.from_state(_roundtrip(legacy)).to_state()["m4"], "inf"
        )
        weighted = WeightedRunningMoments([(1.0, 1e200), (2.0, 1e200)])
        self.assertEqual(weighted.to_state()["total_squared_weight"], "inf")
        back_w = WeightedRunningMoments.from_state(_roundtrip(weighted.to_state()))
        self.assertEqual(back_w.to_state(), weighted.to_state())
        cov = RunningCovariance(2)
        cov.extend([(1e200, 1e200), (-1e200, -1e200), (3e200, 2e200)])
        back_c = RunningCovariance.from_state(_roundtrip(cov.to_state()))
        self.assertEqual(back_c.to_state(), cov.to_state())
        # Fields that cannot be non-finite still refuse the texts.
        good = RunningMoments([1.0, 2.0]).to_state()
        for field in ("shift", "minimum", "maximum"):
            for text in ("inf", "-inf", "nan"):
                self.assert_refused(RunningMoments, {**good, field: text}, f"'{field}'")
        self.assert_refused(RunningMoments, {**good, "count": "inf"}, "'count'")
        self.assert_refused(RunningMoments, {**good, "m2": "-inf"}, "'m2'")
        self.assert_refused(
            RunningMoments, {**good, "m4": "-inf"}, "'m4'", "non-negative"
        )
        # A run whose block states overflow, through a state-restoring combine.
        run = run_blocks(
            tasks.overflow_block, 6, root_seed=5, combine=tasks.combine_overflow
        )
        self.assertTrue(math.isfinite(float.fromhex(run.reduced["moments"]["m4"])))
        self.assertIn(run.reduced["weighted"]["total_squared_weight"], ("inf", "nan"))
        blocks = [RunningMoments.from_state(r["moments"]) for r in run.results]
        self.assertEqual(
            merge_tree(blocks, RunningMoments.merge).to_state(),
            run.reduced["moments"],
        )

    def test_fourth_sum_is_checked(self) -> None:
        """m4 below zero or below m2^2 / n is refused; the equality case is not."""
        good = RunningMoments([1.0, -1.0, 1.0, -1.0, 0.5]).to_state()
        self.assert_refused(
            RunningMoments, {**good, "m4": (-5.0).hex()}, "'m4'", "non-negative"
        )
        self.assert_refused(
            RunningMoments, {**good, "m4": (1e-3).hex()}, "'m4'", "Cauchy-Schwarz"
        )
        two_point = RunningMoments([1.0, -1.0, 1.0, -1.0])
        self.assertEqual(two_point.to_state()["m4"], (4.0).hex())
        RunningMoments.from_state(two_point.to_state())
        rng = random.Random(41)
        for _ in range(400):
            n = rng.randint(2, 30)
            xs = [
                rng.choice([0.0, 1e9, -3e5])
                + rng.choice([1.0, 1e-8, 1e8]) * rng.random()
                for _ in range(n)
            ]
            if rng.random() < 0.3:
                xs = [rng.choice([-1.0, 1.0]) for _ in range(n)]
            acc = RunningMoments(xs)
            self.assertEqual(
                RunningMoments.from_state(acc.to_state()).to_state(), acc.to_state()
            )

    def test_counts_are_bounded_and_named(self) -> None:
        """A huge count is an AccumulatorStateError that names the field."""
        for state in (
            RunningMoments([1.0, 2.0]).to_state(),
            _without_extremes(RunningMoments([1.0, 2.0]).to_state()),
        ):
            self.assert_refused(
                RunningMoments, {**state, "count": 10**400}, "'count'", "2**63"
            )
            self.assert_refused(
                RunningMoments, {**state, "count": 2**63 + 1}, "'count'"
            )
        counter = ModelCallCounter(("A",)).to_state()
        self.assert_refused(
            ModelCallCounter,
            {**counter, "successes": 10**30, "calls": 10**30},
            "2**63",
        )
        self.assert_refused(
            ExceedanceCounter,
            {**ExceedanceCounter().to_state(), "trials": 10**400, "events": 0},
            "'trials'",
        )

    def test_signed_zero_states_are_refused(self) -> None:
        """-0.0 where only +0.0 can occur is refused, with the field named."""
        neg = "-0x0.0p+0"
        empty = RunningMoments().to_state()
        for field in ("shift", "mean", "m2", "m3", "m4"):
            self.assert_refused(RunningMoments, {**empty, field: neg}, f"'{field}'")
        one = RunningMoments([2.5]).to_state()
        for field in ("mean", "m2", "m3", "m4"):
            self.assert_refused(RunningMoments, {**one, field: neg}, f"'{field}'")
        weighted = WeightedRunningMoments().to_state()
        for field in ("shift", "total_weight", "mean", "s", "total_squared_weight"):
            state = {**weighted, field: neg}
            if field == "total_weight":
                continue  # a -0.0 total weight is the same as zero weight
            self.assert_refused(WeightedRunningMoments, state, f"'{field}'")
        cov = RunningCovariance(2).to_state()
        self.assert_refused(
            RunningCovariance, {**cov, "mean": [neg, "0x0.0p+0"]}, "'shift'"
        )
        logw = LogWeightAccumulator().to_state()
        self.assert_refused(LogWeightAccumulator, {**logw, "shift": neg}, "'shift'")
        # Signed zeros that pushes do produce stay accepted.
        for data in ([-0.0], [0.0, -0.0, -0.0], [-0.0, 0.0]):
            acc = RunningMoments(data)
            self.assertEqual(
                RunningMoments.from_state(acc.to_state()).to_state(), acc.to_state()
            )

    def test_evaluate_counts_a_result_that_cannot_be_recorded(self) -> None:
        """An unconvertible integer result is counted as undeclared, then raised."""
        counter = ModelCallCounter(("ValueError",))
        with self.assertRaises(OverflowError):
            counter.evaluate(lambda: 10**400)
        with self.assertRaises(OverflowError):
            counter.evaluate(lambda: Fraction(10**400, 3))
        self.assertEqual(counter.calls, 2)
        self.assertEqual(counter.failure_counts["undeclared"], 2)
        with self.assertRaises(TypeError):
            counter.evaluate(lambda: None)
        self.assertEqual(counter.calls, 3)

        class Stop(BaseException):
            """A BaseException that is not an Exception."""

        def stop() -> float:
            """Raise it."""
            raise Stop

        with self.assertRaises(Stop):
            counter.evaluate(stop, catch=(ValueError,))
        self.assertEqual(counter.calls, 4)
        self.assertEqual(counter.failure_counts["undeclared"], 4)
        with self.assertRaises(ValueError):
            counter.require_all_succeeded()

    def test_catch_may_be_a_generator_but_not_a_single_class(self) -> None:
        """The classes are read once; a bare class is refused before the call."""
        counter = ModelCallCounter(("ValueError", "KeyError"))

        def fail() -> float:
            """Raise a declared failure."""
            raise KeyError("k")

        generator = (c for c in (ValueError, KeyError))
        self.assertIsNone(counter.evaluate(fail, catch=generator))
        self.assertEqual(counter.failure_counts["KeyError"], 1)
        self.assertEqual(counter.failure_counts["undeclared"], 0)
        calls: list[int] = []

        def noted() -> float:
            """Record that the model ran."""
            calls.append(1)
            return 1.0

        with self.assertRaises(TypeError):
            counter.evaluate(noted, catch=ValueError)  # type: ignore[arg-type]
        self.assertEqual(calls, [])
        self.assertEqual(counter.calls, 1)

    def test_correlation_survives_underflow_and_overflow_of_the_product(self) -> None:
        """The roots are multiplied only where the product leaves the range."""
        cov = RunningCovariance(2)
        cov.extend(
            [
                (1.2070693816273626e-160, 2.4141387632547252e-160),
                (9.028458054159237e-161, 1.8056916108318474e-160),
                (6.882482432658657e-162, 1.3764964865317313e-161),
            ]
        )
        for matrix in (cov.correlation_matrix(), cov.correlation_matrix()):
            self.assertLess(abs(matrix[0][1] - 1.0), 1e-12)
        self.assertLess(abs(cov.correlation() - 1.0), 1e-12)
        big = RunningCovariance(2)
        big.extend([(1e80, 2e80), (-1e80, -2e80), (3e80, 6e80)])
        self.assertLess(abs(big.correlation() - 1.0), 1e-12)
        # Where the product is an ordinary double the old expression is used.
        rng = random.Random(42)
        for _ in range(200):
            c = RunningCovariance(3)
            c.extend(
                [
                    tuple(rng.choice([1e-3, 1.0, 1e6]) * rng.random() for _ in range(3))
                    for _ in range(rng.randint(2, 20))
                ]
            )
            m = c._comoment
            for i in range(3):
                for j in range(3):
                    if i == j or m[i][i] <= 0.0 or m[j][j] <= 0.0:
                        continue
                    old = min(1.0, max(-1.0, m[i][j] / math.sqrt(m[i][i] * m[j][j])))
                    self.assertEqual(c.correlation(i, j).hex(), old.hex())


class ResumeEveryStateTests(unittest.TestCase):
    """Cancel and resume with all six state types."""

    N = 7
    ROOT = 2027

    def _run(self, path: Path, **kw: Any) -> Any:
        """Run the six-state task with a checkpoint."""
        return run_blocks(
            tasks.all_states_block,
            self.N,
            root_seed=self.ROOT,
            combine=tasks.combine_all,
            checkpoint=path,
            config_digest="e26-six",
            block_size=tasks.BLOCK,
            n_samples=self.N * tasks.BLOCK,
            **kw,
        )

    def test_every_state_type_resumes_bit_identically(self) -> None:
        """Serial and thread runs, cancelled and resumed, equal a full run."""
        reference = run_blocks(
            tasks.all_states_block,
            self.N,
            root_seed=self.ROOT,
            combine=tasks.combine_all,
        )
        self.assertEqual(
            set(reference.reduced),
            {"moments", "covariance", "weighted", "exceed", "logw", "calls"},
        )
        for executor in ("serial", "thread"):
            with self.subTest(executor=executor), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "run.json"
                with self.assertRaises(BlockRunCancelled) as ctx:
                    self._run(
                        path,
                        executor=executor,
                        workers=1,
                        cancel=lambda p=path: (
                            p.exists() and len(checkpoint_status(p).finished) >= 3
                        ),
                    )
                done = ctx.exception.finished
                run = self._run(path, executor=executor, workers=1)
                self.assertEqual(run.resumed, done)
                self.assertEqual(
                    sorted(run.resumed + run.computed), list(range(self.N))
                )
                self.assertEqual(run.results, reference.results)
                self.assertEqual(run.reduced, reference.reduced)
                total = tasks._ALL["moments"].from_state(run.reduced["moments"])
                self.assertEqual(
                    total.count
                    + total.nonfinite_counts.total
                    + tasks._ALL["calls"].from_state(run.reduced["calls"]).failures,
                    self.N * tasks.BLOCK,
                )


if __name__ == "__main__":
    unittest.main()
