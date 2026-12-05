"""Tests of the confidence-sequence stopping helper and its benchmark record.

The helper has no confidence-sequence arithmetic of its own, so the first
tests feed it fixed data and compare its interval at stopping with the
existing sequence of ``design.betting_sequences`` called directly, using a
stopping loop written here. The refusals, the determinism for a seed and a
small seeded coverage check follow (its tolerance is stated in the test).
The last group checks the stored result file of
``benchmarks/sequential_stopping.py``: the protocol digest against a literal
payload written out here, the counts and Wilson limits recomputed from the
stored columns, the seed partitions, and a rerun of a few stored
replicates. The ``tests/test_stochastic_calibration.py`` protocol is not
touched.

References:
    [EQ-MEAS-PLAN-031], [EQ-MLAB-MCSE-006], [REF-WAUDBY-SMITH-RAMDAS-2024],
    [REF-WILSON-1927].

"""

from __future__ import annotations

import hashlib
import json
import math
import random
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import sequential_stopping as ss  # noqa: E402
from uncertis.measurement.design import (  # noqa: E402
    SequentialStoppingResult,
    empirical_bernstein_confidence_sequence,
    hoeffding_confidence_sequence,
    sequential_bounded_mean,
)
from uncertis.measurement.design.sequential import stopping as module  # noqa: E402

RESULTS = ROOT / "benchmarks" / "results"


def _data(count: int) -> list[float]:
    """Return fixed pseudo-random data in ``[0, 1]`` without a library call.

    A linear congruential sequence modulo 1009 divided by 1008, so the data
    are identical on every platform.

    References:
        No mathematical equation is evaluated.

    """
    values: list[float] = []
    state = 17
    for _ in range(count):
        state = (state * 389 + 71) % 1009
        values.append(state / 1008.0)
    return values


def _replayer(values: list[float]) -> tuple[object, list[int]]:
    """Return a sampler that replays ``values`` and a call counter.

    References:
        No mathematical equation is evaluated.

    """
    calls = [0]

    def draw() -> float:
        """Return the next stored value.

        References:
            No mathematical equation is evaluated.

        """
        value = values[calls[0]]
        calls[0] += 1
        return value

    return draw, calls


def _direct_stop(
    values: list[float],
    batch: int,
    goal: float,
    relative: bool,
    family: str = "eb",
) -> tuple[int, float, float]:
    """Return ``(n, lower, upper)`` of the first look within the goal.

    The loop and the half-width rule are written here; the interval at each
    look comes from a direct call of the existing sequence on the prefix.

    References:
        [EQ-MEAS-PLAN-031], [EQ-MLAB-MCSE-006].

    """
    build = (
        empirical_bernstein_confidence_sequence
        if family == "eb"
        else hoeffding_confidence_sequence
    )
    n = batch
    while True:
        n = min(n, len(values))
        lo, up = build(values[:n], 0.05).interval()
        mean = math.fsum(values[:n]) / n
        limit = goal * abs(mean) if relative else goal
        if 0.5 * (up - lo) <= limit or n >= len(values):
            return n, lo, up
        n += batch


class DirectEquivalenceTests(unittest.TestCase):
    """The interval at stopping is the existing sequence, called directly."""

    def test_interval_equals_direct_call_on_fixed_data(self) -> None:
        """Equality is exact for bounds (0, 1) and for both families."""
        values = _data(600)
        for family, method in (("eb", "prpl-eb"), ("hoeffding", "prpl-h")):
            for goal in (0.2, 0.12):
                n, lo, up = _direct_stop(values, 10, goal, False, family)
                draw, calls = _replayer(values)
                result = sequential_bounded_mean(
                    draw,  # type: ignore[arg-type]
                    bounds=(0.0, 1.0),
                    target_half_width=goal,
                    max_samples=600,
                    batch_size=10,
                    method=method,
                )
                self.assertIsInstance(result, SequentialStoppingResult)
                self.assertEqual(result.n, n)
                self.assertEqual(calls[0], n)
                self.assertEqual((result.lower, result.upper), (lo, up))
                self.assertEqual(result.method, method)
                self.assertEqual(result.estimate, math.fsum(values[:n]) / n)
                self.assertTrue(result.target_met)
                self.assertLessEqual(result.half_width, goal)
                self.assertEqual(result.looks, n // 10)

    def test_the_prefix_property_the_helper_relies_on(self) -> None:
        """The path value at t does not depend on later draws."""
        values = _data(120)
        full = empirical_bernstein_confidence_sequence(values, 0.05)
        for t in (10, 37, 120):
            prefix = empirical_bernstein_confidence_sequence(values[:t], 0.05)
            self.assertEqual(full.interval(t), prefix.interval())

    def test_general_bounds_map_back_affinely(self) -> None:
        """Draws in [2, 5] give the mapped interval of the unit data."""
        unit = _data(500)
        values = [2.0 + 3.0 * u for u in unit]
        mapped = [(v - 2.0) / 3.0 for v in values]
        n, lo, up = _direct_stop(mapped, 25, 0.1, False)
        draw, _ = _replayer(values)
        result = sequential_bounded_mean(
            draw,  # type: ignore[arg-type]
            bounds=(2.0, 5.0),
            target_half_width=0.3,
            max_samples=500,
            batch_size=25,
        )
        self.assertEqual(result.n, n)
        self.assertAlmostEqual(result.lower, 2.0 + 3.0 * lo, places=12)
        self.assertAlmostEqual(result.upper, 2.0 + 3.0 * up, places=12)
        self.assertEqual(result.bounds, (2.0, 5.0))

    def test_relative_goal(self) -> None:
        """A relative goal is a fraction of the absolute sample mean."""
        values = _data(600)
        n, lo, up = _direct_stop(values, 20, 0.3, True)
        draw, _ = _replayer(values)
        result = sequential_bounded_mean(
            draw,  # type: ignore[arg-type]
            bounds=(0.0, 1.0),
            target_half_width=0.3,
            max_samples=600,
            batch_size=20,
            relative=True,
        )
        self.assertEqual((result.n, result.lower, result.upper), (n, lo, up))
        self.assertTrue(result.relative)
        self.assertLessEqual(result.half_width, 0.3 * abs(result.estimate))
        self.assertLess(n, 600)

    def test_confidence_sequence_is_called_not_reimplemented(self) -> None:
        """Every look goes through the existing function, once per look."""
        values = _data(300)
        draw, _ = _replayer(values)
        seen: list[tuple[list[float], float]] = []

        def recording(unit: list[float], alpha: float) -> object:
            """Record a copy of the arguments and call the existing function.

            References:
                [EQ-MEAS-PLAN-031]. No mathematical equation is evaluated.

            """
            seen.append((list(unit), alpha))
            return empirical_bernstein_confidence_sequence(unit, alpha)

        with mock.patch.object(
            module, "empirical_bernstein_confidence_sequence", recording
        ):
            result = sequential_bounded_mean(
                draw,  # type: ignore[arg-type]
                bounds=(0.0, 1.0),
                target_half_width=0.15,
                max_samples=300,
                batch_size=15,
            )
        self.assertEqual(len(seen), result.looks)
        previous = 0
        for unit, alpha in seen:
            self.assertEqual(unit, values[: len(unit)])
            self.assertEqual(len(unit) - previous, 15)
            self.assertEqual(alpha, 0.05)
            previous = len(unit)
        self.assertEqual(previous, result.n)

    def test_empty_running_intersection_raises(self) -> None:
        """Draws of 0 then 1 empty the sequence: refused, not a met target."""
        values = [0.0] * 100 + [1.0] * 5000
        draw, calls = _replayer(values)
        with self.assertRaisesRegex(ValueError, "became empty"):
            sequential_bounded_mean(
                draw,  # type: ignore[arg-type]
                bounds=(0.0, 1.0),
                target_half_width=0.001,
                max_samples=5100,
                batch_size=10,
            )
        self.assertEqual(calls[0], 130)
        lo, up = empirical_bernstein_confidence_sequence(values[:130], 0.05).interval()
        self.assertGreater(lo, up)
        lo, up = empirical_bernstein_confidence_sequence(values[:120], 0.05).interval()
        self.assertLessEqual(lo, up)

    def test_not_met_runs_to_the_maximum_with_a_short_last_batch(self) -> None:
        """An unreachable goal stops at max_samples, even off a batch edge."""
        values = _data(100)
        draw, calls = _replayer(values)
        result = sequential_bounded_mean(
            draw,  # type: ignore[arg-type]
            bounds=(0.0, 1.0),
            target_half_width=1e-6,
            max_samples=25,
            batch_size=10,
        )
        self.assertFalse(result.target_met)
        self.assertEqual((result.n, calls[0], result.looks), (25, 25, 3))
        lo, up = empirical_bernstein_confidence_sequence(values[:25], 0.05).interval()
        self.assertEqual((result.lower, result.upper), (lo, up))

    def test_maximum_equal_to_batch_is_allowed(self) -> None:
        """One look at exactly batch_size draws."""
        draw, _ = _replayer(_data(30))
        result = sequential_bounded_mean(
            draw,  # type: ignore[arg-type]
            bounds=(0.0, 1.0),
            target_half_width=0.01,
            max_samples=30,
            batch_size=30,
        )
        self.assertEqual((result.n, result.looks), (30, 1))


class DeterminismAndRefusalTests(unittest.TestCase):
    """Seeded runs repeat; invalid inputs and draws are refused."""

    @staticmethod
    def _run(seed: int) -> SequentialStoppingResult:
        """Run a Bernoulli(0.3) stream from ``seed``.

        References:
            No mathematical equation is evaluated.

        """
        rng = random.Random(seed)
        return sequential_bounded_mean(
            lambda: 1.0 if rng.random() < 0.3 else 0.0,
            bounds=(0.0, 1.0),
            target_half_width=0.12,
            max_samples=5000,
            batch_size=25,
        )

    def test_deterministic_for_a_seed(self) -> None:
        """The same seed gives the same result; other seeds differ."""
        first = self._run(4242)
        self.assertEqual(first, self._run(4242))
        self.assertTrue(first.target_met)
        self.assertTrue(first.lower <= first.estimate <= first.upper)
        sizes = {self._run(seed).n for seed in range(4243, 4253)}
        self.assertGreater(len(sizes), 1)

    def test_draw_outside_the_bounds_raises_and_stops_drawing(self) -> None:
        """A violating draw raises before more draws are taken."""
        for bad in (1.0000001, -0.2, 7.0):
            values = [0.5] * 12 + [bad] + [0.5] * 50
            draw, calls = _replayer(values)
            with self.assertRaisesRegex(ValueError, "outside the declared bounds"):
                sequential_bounded_mean(
                    draw,  # type: ignore[arg-type]
                    bounds=(0.0, 1.0),
                    target_half_width=0.01,
                    max_samples=60,
                    batch_size=10,
                )
            self.assertEqual(calls[0], 13)

    def test_non_finite_and_non_numeric_draws_raise(self) -> None:
        """NaN, infinity and strings are refused."""
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                sequential_bounded_mean(
                    lambda bad=bad: bad,
                    bounds=(0.0, 1.0),
                    target_half_width=0.1,
                    max_samples=10,
                    batch_size=5,
                )
        with self.assertRaises(TypeError):
            sequential_bounded_mean(
                lambda: "0.5",  # type: ignore[arg-type,return-value]
                bounds=(0.0, 1.0),
                target_half_width=0.1,
                max_samples=10,
                batch_size=5,
            )

    def test_argument_refusals(self) -> None:
        """Targets, sizes, level, bounds, method and callability."""
        base: dict[str, object] = {
            "bounds": (0.0, 1.0),
            "target_half_width": 0.1,
            "max_samples": 100,
            "batch_size": 10,
        }

        def call(**changes: object) -> object:
            """Call the helper with ``base`` changed by ``changes``.

            References:
                No mathematical equation is evaluated.

            """
            args = {**base, **changes}
            return sequential_bounded_mean(lambda: 0.5, **args)  # type: ignore[arg-type]

        for goal in (0.0, -0.1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                call(target_half_width=goal)
        with self.assertRaisesRegex(ValueError, "max_samples"):
            call(max_samples=9)
        for size in (0, -3):
            with self.assertRaises(ValueError):
                call(batch_size=size)
            with self.assertRaises(ValueError):
                call(max_samples=size)
        for level in (0.0, 1.0, -0.1, math.nan):
            with self.assertRaises(ValueError):
                call(alpha=level)
        for bounds in ((1.0, 1.0), (2.0, 1.0), (0.0, math.inf), (math.nan, 1.0)):
            with self.assertRaises(ValueError):
                call(bounds=bounds)
        for bounds in ((0.0, 1.0, 5.0), (0.0,), (), (-1e308, 1e308)):
            with self.assertRaises(ValueError):
                call(bounds=bounds)
        for size in (10.0, 2.5, True):
            with self.assertRaises(ValueError):
                call(batch_size=size)
            with self.assertRaises(ValueError):
                call(max_samples=size)
        with self.assertRaises(ValueError):
            call(method="hedged")
        with self.assertRaises(TypeError):
            sequential_bounded_mean(
                0.5,  # type: ignore[arg-type]
                bounds=(0.0, 1.0),
                target_half_width=0.1,
                max_samples=10,
            )


def _naive_z_stop(rng: random.Random, batch: int, goal: float) -> int:
    """Return the sample size at which a repeated normal interval stops.

    The rule is written here: after every batch, stop when
    ``1.96 s / sqrt(n)`` is at most ``goal``.

    References:
        [REF-ROBERT-CASELLA-2004, Chapters 3-4].

    """
    total = 0.0
    total_sq = 0.0
    n = 0
    while True:
        for _ in range(batch):
            x = 1.0 if rng.random() < 0.3 else 0.0
            total += x
            total_sq += x * x
            n += 1
        variance = max(total_sq - total * total / n, 0.0) / (n - 1)
        if 1.959963984540054 * math.sqrt(variance / n) <= goal or n >= 20000:
            return n


class SeededCoverageTests(unittest.TestCase):
    """A small coverage check and a cost comparison, a few seconds long."""

    def test_coverage_of_the_sequence_under_stopping(self) -> None:
        """Preregistered tolerance: at most 18 misses in 150 replicates.

        The guaranteed miscoverage is at most 0.05, so the expected number
        of misses is at most 7.5 with standard deviation at most 2.67; the
        mean plus four standard deviations is 18.18 and the limit is 18
        (rounded down, so stricter). A false alarm for a true miscoverage of
        0.05 has probability 1.9e-4 (P(misses >= 19)). The power is low: a
        rule with miscoverage 0.0555 (the naive rules) passes with
        probability about 0.999 and one with 0.0758 with about 0.98; the
        test fails with substantial probability only for miscoverage of
        about 0.12 or more (pass probability 0.56 at 0.12, 0.18 at 0.15).
        It detects gross breakage and does not separate the sequence from a
        naive rule. The seeds (9000000 to 9000149) are outside both
        benchmark partitions. Bernoulli(0.3), half-width goal 0.1, batch 25.

        """
        misses = 0
        for seed in range(9_000_000, 9_000_150):
            rng = random.Random(seed)
            result = sequential_bounded_mean(
                lambda rng=rng: 1.0 if rng.random() < 0.3 else 0.0,
                bounds=(0.0, 1.0),
                target_half_width=0.1,
                max_samples=3000,
                batch_size=25,
            )
            self.assertTrue(result.target_met)
            if not result.lower <= 0.3 <= result.upper:
                misses += 1
        self.assertLessEqual(misses, 18)

    def test_the_sequence_needs_more_draws_than_the_nominal_rule(self) -> None:
        """The price of coverage under stopping: a larger sample size."""
        for seed in range(9_001_000, 9_001_008):
            nominal = _naive_z_stop(random.Random(seed), 25, 0.1)
            rng = random.Random(seed)
            result = sequential_bounded_mean(
                lambda rng=rng: 1.0 if rng.random() < 0.3 else 0.0,
                bounds=(0.0, 1.0),
                target_half_width=0.1,
                max_samples=3000,
                batch_size=25,
            )
            self.assertGreater(result.n, 2 * nominal)


# The literal payload of the protocol digest, written out independently of
# the benchmark module.
_LITERAL_PAYLOAD = {
    "cases": [
        {
            "name": "S1-bernoulli-abs",
            "number": 1,
            "integrand": "bernoulli",
            "mean": 0.3,
            "target": 0.05,
            "relative": False,
        },
        {
            "name": "S2-beta-abs",
            "number": 2,
            "integrand": "beta-2-5",
            "mean": 0.2857142857142857,
            "target": 0.03,
            "relative": False,
        },
        {
            "name": "S3-u8-abs",
            "number": 3,
            "integrand": "u8",
            "mean": 0.1111111111111111,
            "target": 0.02,
            "relative": False,
        },
        {
            "name": "S4-bernoulli-rel",
            "number": 4,
            "integrand": "bernoulli",
            "mean": 0.3,
            "target": 0.2,
            "relative": True,
        },
    ],
    "bases": {"development": 2000000, "validation": 6000000},
    "block": 10000,
    "m_cs": 1000,
    "m_naive": 10000,
    "batch": 20,
    "max_samples": 20000,
    "alpha": 0.05,
    "nominal": 0.95,
    "z95": 1.959963984540054,
    "rules": ["cs", "naive-z", "naive-t"],
    "cs_method": "prpl-eb",
    "bounds": [0.0, 1.0],
    "verdict_rule": "wilson upper limit below nominal is a shortfall",
}


def _wilson_lower(hits: int, n: int) -> float:
    """Return the lower 95 percent Wilson limit, written out here.

    References:
        [REF-WILSON-1927]. The formula is rewritten, not imported.

    """
    z = 1.959963984540054
    share = hits / n
    centre = (share + z * z / (2 * n)) / (1 + z * z / n)
    half = (
        z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    )
    return max(0.0, centre - half)


def _wilson_upper(hits: int, n: int) -> float:
    """Return the upper 95 percent Wilson limit, written out here.

    References:
        [REF-WILSON-1927]. The formula is rewritten, not imported.

    """
    z = 1.959963984540054
    share = hits / n
    centre = (share + z * z / (2 * n)) / (1 + z * z / n)
    half = (
        z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    )
    return min(1.0, centre + half)


class StoredResultTests(unittest.TestCase):
    """The committed validation record is consistent with the protocol."""

    @classmethod
    def setUpClass(cls) -> None:
        """Load the stored summary and replicate files.

        References:
            No mathematical equation is evaluated.

        """
        cls.summary = json.loads(
            (RESULTS / "sequential-stopping-validation-summary.json").read_text(
                encoding="utf-8"
            )
        )
        cls.replicates = json.loads(
            (RESULTS / "sequential-stopping-validation-replicates.json").read_text(
                encoding="utf-8"
            )
        )

    def test_digest_matches_the_literal_payload_and_the_module(self) -> None:
        """The stored digest is that of the literal protocol."""
        text = json.dumps(_LITERAL_PAYLOAD, sort_keys=True)
        expected = hashlib.sha256(text.encode("utf-8")).hexdigest()
        self.assertEqual(ss.protocol_fingerprint(), expected)
        self.assertEqual(self.summary["protocol_sha256"], expected)
        self.assertEqual(self.replicates["protocol_sha256"], expected)
        self.assertEqual(self.summary["partition"], "validation")

    def test_counts_and_verdicts_follow_from_the_columns(self) -> None:
        """Hits, means and verdicts are recomputed from stored columns."""
        by_name = {spec["name"]: spec for spec in _LITERAL_PAYLOAD["cases"]}  # type: ignore[attr-defined]
        rows = self.summary["cases"]
        self.assertEqual(len(rows), 12)
        for row in rows:
            cols = self.replicates["replicates_by_case"][row["case"]][row["rule"]]
            m = len(cols["n"])
            expected_m = 1000 if row["rule"] == "cs" else 10000
            self.assertEqual((row["replicates"], m), (expected_m, expected_m))
            hits = sum(cols["covered"])
            self.assertEqual(row["hits"], hits)
            self.assertEqual(row["coverage"], hits / m)
            self.assertAlmostEqual(row["mean_n"], math.fsum(cols["n"]) / m, places=9)
            self.assertAlmostEqual(
                row["share_target_met"], sum(cols["met"]) / m, places=12
            )
            self.assertLessEqual(max(cols["n"]), 20000)
            refuted = _wilson_upper(hits, m) < 0.95
            self.assertAlmostEqual(
                row["coverage_wilson_upper"], _wilson_upper(hits, m), places=9
            )
            self.assertAlmostEqual(
                row["coverage_wilson_lower"], _wilson_lower(hits, m), places=9
            )
            if row["rule"] == "cs":
                text = "COVERAGE BELOW 0.95" if refuted else "consistent with >= 0.95"
            else:
                text = "shortfall detected" if refuted else "no shortfall detected"
            self.assertEqual(row["verdict"], text)
            if row["rule"] == "cs":
                mean = by_name[row["case"]]["mean"]
                again = sum(
                    1
                    for lo, up in zip(cols["lower"], cols["upper"], strict=True)
                    if lo <= mean <= up
                )
                self.assertEqual(again, hits)

    def test_seed_partitions_are_disjoint_and_refusals(self) -> None:
        """Validation and development blocks do not overlap."""
        ss.assert_disjoint_partitions()
        dev = ss.seed_block(ss.CASES[0], "development", ss.BLOCK)
        val = ss.seed_block(ss.CASES[-1], "validation", ss.BLOCK)
        self.assertFalse(set(dev) & set(val))
        starts = [
            ss.seed_block(spec, part, 2).start
            for part in ("development", "validation")
            for spec in ss.CASES
        ]
        self.assertEqual(len(set(starts)), 8)
        with self.assertRaises(ValueError):
            ss.assert_disjoint_partitions(
                bases={"development": 2_000_000, "validation": 2_020_000}
            )
        with self.assertRaises(ValueError):
            ss.seed_block(ss.CASES[0], "test", 10)
        with self.assertRaises(ValueError):
            ss.seed_block(ss.CASES[0], "validation", ss.BLOCK + 1)
        with self.assertRaises(ValueError):
            ss.assert_disjoint_partitions((ss.CASES[0], ss.CASES[0]))

    def test_stored_replicates_reproduce_from_their_seeds(self) -> None:
        """Rerun a few Bernoulli replicates and compare with the file.

        Bernoulli draws are exact on every platform; the sequence uses
        ``log`` and ``sqrt``, so the interval is compared to 1e-9.

        """
        spec = ss.CASES[0]
        cols = self.replicates["replicates_by_case"][spec.name]
        for i in (0, 1, 2):
            seed = ss.seed_block(spec, "validation", 10)[i]
            out = ss.run_cs(spec, seed)
            self.assertEqual(out.n, cols["cs"]["n"][i])
            self.assertAlmostEqual(out.lower, cols["cs"]["lower"][i], places=9)
            self.assertAlmostEqual(out.upper, cols["cs"]["upper"][i], places=9)
        for i in range(0, 10000, 125):
            seed = ss.seed_block(spec, "validation", 10000)[i]
            out = ss.run_naive(spec, seed, lambda _n: ss.Z95)
            self.assertEqual(out.n, cols["naive-z"]["n"][i])
            self.assertEqual(int(out.covers(spec.mean)), cols["naive-z"]["covered"][i])


if __name__ == "__main__":
    unittest.main()
