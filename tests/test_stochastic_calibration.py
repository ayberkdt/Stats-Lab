"""Fast regression tests of the stochastic calibration suite.

The recorded run of ``benchmarks/stochastic_calibration.py`` uses 1000
replicates per case. Here every case runs with a few dozen replicates on the
development seeds, and only properties that hold with a very large margin are
asserted: the negative control is far from nominal, the Wilson interval of a
rare-event probability covers more often than the Wald interval (empirically
and exactly), the seed partitions are disjoint and the harness refuses a
design in which they overlap, and the per-replicate outputs are retained.
The analytic figures of the harness are recomputed here by independent
routes (a double sum, exact fractions, numerical quadrature).

References:
    [REF-MORRIS-WHITE-CROWTHER-2019, Table 6], [REF-WILSON-1927],
    [EQ-MLAB-MCSE-003], [EQ-MLAB-MCSE-004], [EQ-MLAB-MCSE-005].

"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import math
import sys
import tempfile
import unittest
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import stochastic_calibration as sc  # noqa: E402

DEV = "development"
BY_NAME = {spec.name: spec for spec in sc.CASES}


def _wilson(count: int, n: int) -> tuple[Fraction, Fraction]:
    """Return the 95 percent Wilson limits as floats wrapped in fractions.

    The test needs only which counts cover; ``z`` is the quantile of the
    standard normal law to the 15 digits printed in the literature.

    References:
        [REF-WILSON-1927]. The formula is rewritten here, not imported.

    """
    z = 1.959963984540054
    share = count / n
    centre = (share + z * z / (2 * n)) / (1 + z * z / n)
    half = (
        z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    )
    lower = 0.0 if count == 0 else centre - half
    upper = 1.0 if count == n else centre + half
    return Fraction(lower), Fraction(upper)


def _wald(count: int, n: int) -> tuple[Fraction, Fraction]:
    """Return the 95 percent Wald limits.

    References:
        [REF-ROBERT-CASELLA-2004, Chapter 3]. The formula is rewritten here.

    """
    z = 1.959963984540054
    share = count / n
    half = z * math.sqrt(share * (1 - share) / n)
    return Fraction(share - half), Fraction(share + half)


def _exact_coverage(
    interval: Callable[[int, int], tuple[Fraction, Fraction]], n: int, p: Fraction
) -> Fraction:
    """Return the exact coverage with fractional binomial probabilities.

    References:
        [EQ-MLAB-MCSE-005]. Independent of the harness: exact integers.

    """
    total = Fraction(0)
    for count in range(n + 1):
        lower, upper = interval(count, n)
        if lower <= p <= upper:
            total += math.comb(n, count) * p**count * (1 - p) ** (n - count)
    return total


class SeedPartitionTests(unittest.TestCase):
    """The development and validation seeds are disjoint and checked."""

    def test_blocks_of_the_two_partitions_do_not_intersect(self) -> None:
        """Every case has disjoint development and validation seed blocks."""
        seeds: dict[str, set[int]] = {DEV: set(), "validation": set()}
        for partition in seeds:
            numbers = {spec.number: spec for spec in sc.CASES}
            self.assertEqual(
                BY_NAME["C3-rare-event-wilson"].number,
                BY_NAME["C3-rare-event-wald"].number,
            )
            for spec in numbers.values():
                block = set(sc.seed_block(spec, partition, sc.BLOCK))
                self.assertEqual(len(block), sc.BLOCK)
                self.assertFalse(block & seeds[partition], spec.name)
                seeds[partition] |= block
        self.assertFalse(seeds[DEV] & seeds["validation"])
        sc.assert_disjoint_partitions()

    def test_overlapping_partitions_are_refused(self) -> None:
        """A validation base inside the development range raises ValueError."""
        with self.assertRaises(ValueError):
            sc.assert_disjoint_partitions(
                bases={DEV: 1_000_000, "validation": 1_000_000 + 2 * sc.BLOCK}
            )
        with self.assertRaises(ValueError):
            sc.assert_disjoint_partitions(
                bases={DEV: 1_000_000, "validation": 1_000_000}
            )

    def test_duplicated_case_number_is_refused_unless_declared(self) -> None:
        """Two undeclared cases with one number share a block and are refused."""
        smooth = BY_NAME["C5-rqmc-smooth"]
        duplicate = dataclasses.replace(
            BY_NAME["C5-rqmc-discontinuous"], number=smooth.number
        )
        cases = [c for c in sc.CASES if c.name != duplicate.name] + [duplicate]
        with self.assertRaises(ValueError):
            sc.assert_disjoint_partitions(cases=cases)
        # The declared pair shares a number and is accepted.
        self.assertEqual(
            BY_NAME["C3-rare-event-wilson"].number,
            BY_NAME["C3-rare-event-wald"].number,
        )
        sc.assert_disjoint_partitions()

    def test_duplicate_names_and_split_pairs_are_refused(self) -> None:
        """A repeated case name, or a declared pair with two numbers, raises."""
        wald = BY_NAME["C3-rare-event-wald"]
        with self.assertRaises(ValueError):
            sc.assert_disjoint_partitions(cases=[*sc.CASES, sc.CASES[0]])
        moved = dataclasses.replace(wald, number=99)
        cases = [c for c in sc.CASES if c.name != wald.name] + [moved]
        with self.assertRaises(ValueError):
            sc.assert_disjoint_partitions(cases=cases)

    def test_unknown_partition_and_bad_count_are_refused(self) -> None:
        """An unknown partition or a block overflow raises ValueError."""
        spec = sc.CASES[0]
        with self.assertRaises(ValueError):
            sc.seed_block(spec, "holdout", 10)
        with self.assertRaises(ValueError):
            sc.seed_block(spec, DEV, sc.BLOCK + 1)
        with self.assertRaises(ValueError):
            sc.run_suite(DEV, 5, only=["no-such-case"])


class AnalyticFigureTests(unittest.TestCase):
    """The analytic targets agree with independent computations."""

    def test_ar1_variance_of_the_mean_by_a_double_sum(self) -> None:
        """The closed sum equals the double sum of the autocovariances."""
        rho, n = sc.AR1_RHO, 200
        double = math.fsum(rho ** abs(i - j) for i in range(n) for j in range(n)) / n**2
        self.assertAlmostEqual(sc.ar1_mean_variance(rho, n) / double, 1.0, places=12)
        # About 18.1 times the IID variance 1/n at n = 200 (19 in the limit):
        # the reason the control fails.
        self.assertAlmostEqual(sc.ar1_mean_variance(rho, n) * n, 18.1, places=6)

    def test_pareto_variance_and_tail_target(self) -> None:
        """Pareto(3, 1) variance is 3/4; the normal tail matches quadrature."""
        self.assertEqual(sc.pareto_variance(), 0.75)
        steps = 4000
        top = 14.0
        width = (top - 4.0) / steps
        density = [
            math.exp(-0.5 * (4.0 + i * width) ** 2) / math.sqrt(2.0 * math.pi)
            for i in range(steps + 1)
        ]
        simpson = (
            width
            / 3.0
            * (
                density[0]
                + density[-1]
                + 4.0 * math.fsum(density[1:-1:2])
                + 2.0 * math.fsum(density[2:-1:2])
            )
        )
        self.assertAlmostEqual(sc.TAIL_TARGET / simpson, 1.0, places=9)

    def test_hashed_targets_are_written_out(self) -> None:
        """The digest does not depend on the platform's erfc or pow."""
        # 0.5 * math.erfc(4 / sqrt 2) is not the same on every platform
        # (the CI runner gave 3.167124183311997e-05); the digest
        # hashes the written-out double of the recorded run instead.
        self.assertEqual(sc.TAIL_TARGET, 3.1671241833119965e-05)
        self.assertEqual(sc.RQMC_SMOOTH_TARGET, 5.0732141117728515)
        computed = 0.5 * math.erfc(4.0 / math.sqrt(2.0))
        self.assertLess(abs(sc.TAIL_TARGET / computed - 1.0), 1e-13)
        self.assertLess(abs(sc.RQMC_SMOOTH_TARGET / (math.e - 1.0) ** 3 - 1.0), 1e-14)

    def test_exact_binomial_coverage_matches_exact_fractions(self) -> None:
        """Wilson and Wald exact coverages equal the fraction sums."""
        p = Fraction(1, 1000)
        for name, ours, theirs in (
            ("wilson", sc._wilson, _wilson),
            ("wald", sc._wald, _wald),
        ):
            exact = float(_exact_coverage(theirs, sc.RARE_N, p))
            harness = sc.exact_binomial_coverage(ours, sc.RARE_N, sc.RARE_P)
            self.assertAlmostEqual(harness, exact, places=10, msg=name)
        wilson = sc.exact_binomial_coverage(sc._wilson, sc.RARE_N, sc.RARE_P)
        wald = sc.exact_binomial_coverage(sc._wald, sc.RARE_N, sc.RARE_P)
        self.assertGreater(wilson, wald + 0.05)


class CaseRunTests(unittest.TestCase):
    """Each case runs with a small replicate count and keeps its outputs."""

    def test_every_case_runs_and_keeps_replicate_outputs(self) -> None:
        """Replicate records have the seeds of the block and finite fields."""
        summaries, raw = sc.run_suite(DEV, 20)
        self.assertEqual([s["case"] for s in summaries], [c.name for c in sc.CASES])
        for spec in sc.CASES:
            records = raw[spec.name]
            self.assertEqual(len(records), 20)
            self.assertEqual(
                [r.seed for r in records], list(sc.seed_block(spec, DEV, 20))
            )
            for r in records:
                self.assertFalse(r.failed)
                self.assertTrue(
                    all(
                        math.isfinite(v)
                        for v in (r.estimate, r.standard_error, r.lower, r.upper)
                    )
                )
                self.assertLessEqual(r.lower, r.estimate)
                self.assertLessEqual(r.estimate, r.upper)

    def test_runs_are_deterministic(self) -> None:
        """The same seeds give the same replicate outputs."""
        spec = BY_NAME["C4-importance-normal-tail"]
        first = sc.run_replicates(spec, DEV, 5)
        second = sc.run_replicates(spec, DEV, 5)
        self.assertEqual(first, second)

    def test_negative_control_is_far_below_nominal(self) -> None:
        """An AR(1) chain treated as IID covers far below 0.95."""
        spec = BY_NAME["C6-ar1-treated-as-iid"]
        records = sc.run_replicates(spec, DEV, 100)
        summary = sc.summarize_case(spec, records, 0.0)
        self.assertLess(summary["coverage"], 0.80)
        self.assertEqual(summary["outcome"], "detected")
        # The reported standard error is about a quarter of the true spread.
        self.assertLess(summary["rms_reported_se"] / summary["empirical_sd"], 0.5)

    def test_wilson_covers_at_least_as_often_as_wald_for_a_rare_event(self) -> None:
        """On the same replicates the Wilson count of hits is not smaller."""
        wilson_spec = BY_NAME["C3-rare-event-wilson"]
        wald_spec = BY_NAME["C3-rare-event-wald"]
        wilson = sc.run_replicates(wilson_spec, DEV, 300)
        wald = sc.run_replicates(wald_spec, DEV, 300)
        self.assertEqual([r.estimate for r in wilson], [r.estimate for r in wald])
        hits_wilson = sum(r.covers(wilson_spec.target) for r in wilson)
        hits_wald = sum(r.covers(wald_spec.target) for r in wald)
        self.assertGreaterEqual(hits_wilson, hits_wald)
        self.assertEqual(sc.summarize_case(wald_spec, wald, 0.0)["outcome"], "detected")

    def test_outputs_are_written_with_all_replicates(self) -> None:
        """The command line writes a summary and the replicate columns."""
        with tempfile.TemporaryDirectory() as folder:
            with contextlib.redirect_stdout(io.StringIO()):
                code = sc.main(
                    [
                        "--partition",
                        DEV,
                        "--replicates",
                        "7",
                        "--only",
                        "C6-ar1-treated-as-iid",
                        "--out-dir",
                        folder,
                    ]
                )
            self.assertEqual(code, 0)
            rows = json.loads(
                (
                    Path(folder) / f"stochastic-calibration-{DEV}-replicates.json"
                ).read_text(encoding="utf-8")
            )["replicates_by_case"]["C6-ar1-treated-as-iid"]
            for column in ("seed", "estimate", "standard_error", "lower", "upper"):
                self.assertEqual(len(rows[column]), 7, column)
            summary = json.loads(
                (Path(folder) / f"stochastic-calibration-{DEV}-summary.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(summary["protocol_sha256"], sc.protocol_fingerprint())


class ProtocolBindingTests(unittest.TestCase):
    """The digest, the generators and the committed records agree."""

    def test_generators_use_the_declared_sample_sizes(self) -> None:
        """Each generator draws the number of values its case declares."""
        seen: dict[str, int] = {}

        def spy(label: str, index: int, original):  # type: ignore[no-untyped-def]
            def wrapper(*args, **kwargs):  # type: ignore[no-untyped-def]
                value = args[index]
                seen[label] = value if isinstance(value, int) else len(list(value))
                return original(*args, **kwargs)

            return wrapper

        patches = [
            mock.patch.object(sc, "estimate_mean", spy("mean", 0, sc.estimate_mean)),
            mock.patch.object(
                sc,
                "importance_sampling_normal_mean",
                spy("is", 2, sc.importance_sampling_normal_mean),
            ),
            mock.patch.object(sc, "rqmc_mean", spy("rqmc", 2, sc.rqmc_mean)),
        ]
        expected = {
            "C1-skewed-bounded-mean": "mean",
            "C2-pareto-mean-small-n": "mean",
            "C6-ar1-treated-as-iid": "mean",
            "C4-importance-normal-tail": "is",
            "C5-rqmc-smooth": "rqmc",
            "C5-rqmc-discontinuous": "rqmc",
        }
        with patches[0], patches[1], patches[2]:
            for name, label in expected.items():
                seen.clear()
                sc.GENERATORS[name](1)
                self.assertEqual(seen[label], BY_NAME[name].sample_size, name)
        # Rare events: the count cannot exceed the declared trials, and the
        # interval is built for that many trials.
        wilson = sc.GENERATORS["C3-rare-event-wilson"](1)
        n = BY_NAME["C3-rare-event-wilson"].sample_size
        self.assertAlmostEqual(wilson.estimate * n, round(wilson.estimate * n))
        self.assertEqual(BY_NAME["C3-rare-event-wald"].sample_size, n)

    def test_committed_summaries_carry_the_current_digest(self) -> None:
        """A change to the protocol makes the recorded results stale, loudly."""
        folder = ROOT / "benchmarks" / "results"
        for partition, count in (("validation", 1000), ("development", 200)):
            path = folder / f"stochastic-calibration-{partition}-summary.json"
            record = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(record["protocol_sha256"], sc.protocol_fingerprint())
            self.assertEqual(record["replicates"], count)

    def test_digest_covers_pairing_and_generator_constants(self) -> None:
        """Dropping the declared pair changes the digest."""
        before = sc.protocol_fingerprint()
        with mock.patch.object(sc, "PAIRED_CASES", ()):
            self.assertNotEqual(sc.protocol_fingerprint(), before)
        with mock.patch.object(sc, "RQMC_RANDOMIZATIONS", 11):
            self.assertNotEqual(sc.protocol_fingerprint(), before)


class FailedReplicateTests(unittest.TestCase):
    """An estimator that raises is reported, not allowed to crash the run."""

    def test_always_failing_estimator_is_counted_as_misses(self) -> None:
        """All replicates fail: coverage 0, outcome FAIL, files written."""

        def raiser(seed: int) -> sc.Replicate:
            raise RuntimeError("estimator failed")

        name = "C1-skewed-bounded-mean"
        with mock.patch.dict(sc.GENERATORS, {name: raiser}):
            summaries, raw = sc.run_suite(DEV, 5, only=[name])
            summary = summaries[0]
            self.assertEqual(summary["failures"], 5)
            self.assertEqual(summary["coverage"], 0.0)
            self.assertEqual(summary["outcome"], "FAIL")
            self.assertTrue(math.isnan(summary["bias"]))
            self.assertTrue(all(r.failed for r in raw[name]))
            with tempfile.TemporaryDirectory() as folder:
                with contextlib.redirect_stdout(io.StringIO()):
                    code = sc.main(
                        [
                            "--partition",
                            DEV,
                            "--replicates",
                            "5",
                            "--only",
                            name,
                            "--out-dir",
                            folder,
                        ]
                    )
                self.assertEqual(code, 1)
                files = sorted(p.name for p in Path(folder).iterdir())
                self.assertEqual(len(files), 2)

    def test_a_single_good_replicate_is_not_enough_for_the_rule(self) -> None:
        """One success among failures: misses counted, measures undefined."""
        spec = BY_NAME["C6-ar1-treated-as-iid"]
        records = [
            sc.Replicate(i, math.nan, math.nan, math.nan, math.nan, True)
            for i in range(4)
        ]
        records.append(sc.Replicate(9, 0.0, 0.1, -0.2, 0.2, False))
        summary = sc.summarize_case(spec, records, 0.0)
        self.assertEqual(summary["failures"], 4)
        self.assertEqual(summary["coverage"], 0.2)
        self.assertEqual(summary["outcome"], "FAIL")
        self.assertFalse(summary["bias_ok"])


class AcceptanceRuleTests(unittest.TestCase):
    """The preregistered rule on synthetic replicates with known coverage."""

    def _records(self, hits: int, offset: float) -> list[sc.Replicate]:
        """Return 1000 records, ``hits`` of them covering target 0.

        Estimates alternate in sign so their mean is ``offset``.
        """
        records = []
        for i in range(1000):
            estimate = offset + (0.5 if i % 2 == 0 else -0.5)
            # A covering interval has half-width 1, a missing one lies far above.
            shift = 0.0 if i < hits else 10.0
            records.append(
                sc.Replicate(
                    i,
                    estimate,
                    0.5,
                    estimate - 1.0 + shift,
                    estimate + 1.0 + shift,
                    False,
                )
            )
        return records

    def test_nominal_coverage_passes_and_low_coverage_fails(self) -> None:
        """950 of 1000 passes; 900 of 1000 fails; so does a large bias."""
        spec = sc.CaseSpec("synthetic", 99, "calibration", "x", 0.0, "y", 10)
        passing = sc.summarize_case(spec, self._records(950, 0.0), 0.0)
        self.assertEqual(passing["outcome"], "pass")
        self.assertEqual(passing["coverage"], 0.95)
        low = sc.summarize_case(spec, self._records(900, 0.0), 0.0)
        self.assertEqual(low["outcome"], "FAIL")
        self.assertEqual(low["coverage_verdict"], "refuted")
        biased = sc.summarize_case(spec, self._records(1000, 0.2), 0.0)
        self.assertFalse(biased["bias_ok"])
        self.assertEqual(biased["outcome"], "FAIL")

    def test_negative_control_that_passes_is_not_detected(self) -> None:
        """A control whose rule passes is reported as NOT DETECTED."""
        spec = sc.CaseSpec("control", 98, "negative-control", "x", 0.0, "y", 10)
        summary = sc.summarize_case(spec, self._records(950, 0.0), 0.0)
        self.assertEqual(summary["outcome"], "NOT DETECTED")

    def test_fingerprint_depends_on_the_replicate_count(self) -> None:
        """The protocol digest is stable and changes with the design."""
        self.assertEqual(sc.protocol_fingerprint(), sc.protocol_fingerprint())
        self.assertNotEqual(sc.protocol_fingerprint(), sc.protocol_fingerprint(500))


if __name__ == "__main__":
    unittest.main()
