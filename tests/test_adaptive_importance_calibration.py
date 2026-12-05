"""Tests of the calibration benchmark for adaptive importance sampling.

Reference values come from routes written here: closed forms of the failure
probabilities recomputed by composite Simpson quadrature of the normal density
(not by ``erfc``), the exact binomial mass function for the power of the
verdict rule, a Wilson interval rewritten from its formula, a by-hand replay of
the fixed-proposal importance-sampling estimate from the first random numbers
of a generator, and a summary of a small synthetic set of records computed by
hand. The stored result files of ``benchmarks/adaptive_importance_calibration.py``
are checked against the protocol digest written out below, and every coverage,
verdict, ratio, quantile and split count is recomputed from the stored columns.
A few replicates are rerun from their seeds. No test asserts an expected
outcome of a calibration row: the stored verdicts are results.

References:
    [EQ-REL-ICE-005], [EQ-REL-SIS-001], [EQ-MC-IS-001], [REF-WILSON-1927].

"""

from __future__ import annotations

import hashlib
import json
import math
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import adaptive_importance_calibration as bench  # noqa: E402

RESULTS = ROOT / "benchmarks" / "results"
STEM = "adaptive-importance-calibration"


def _wilson(hits: int, n: int) -> tuple[float, float]:
    """Return the 95 percent Wilson limits, written out here.

    References:
        [REF-WILSON-1927]. The formula is rewritten, not imported.

    """
    z = 1.959963984540054
    share = hits / n
    centre = (share + z * z / (2 * n)) / (1 + z * z / n)
    half = (
        z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    )
    return max(0.0, centre - half), min(1.0, centre + half)


def _quantile7(values: list[float], probability: float) -> float:
    """Return the type-7 quantile, written out here.

    References:
        [EQ-STAT-QUANT-001].

    """
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (position - low) * (ordered[high] - ordered[low])


def _normal_tail(x: float) -> float:
    """Return ``P(Z > x)`` by composite Simpson quadrature of the density.

    The integral over ``[x, x + 14]`` is cut into 7000 panels (width 0.002);
    the neglected tail beyond ``x + 14`` is below ``1e-40``.

    References:
        Classical normal density; the quadrature is an independent route to
        ``math.erfc``. No registry key.

    """
    steps = 7000
    width = 14.0 / steps

    def density(t: float) -> float:
        """Return the standard normal density."""
        return math.exp(-0.5 * t * t) / math.sqrt(2.0 * math.pi)

    total = density(x) + density(x + 14.0)
    for i in range(1, steps):
        total += (4.0 if i % 2 else 2.0) * density(x + i * width)
    return total * width / 3.0


_LITERAL_UNITS = (
    [f"ce-n200-b{b}" for b in (2, 3, 4, 5)]
    + [f"ce-n1000-b{b}" for b in (2, 3, 4, 5)]
    + [f"ice-n200-b{b}" for b in (2, 3, 4, 5)]
    + [f"ice-n1000-b{b}" for b in (2, 3, 4, 5)]
    + [f"sis-n1000-b{b}" for b in (2, 3, 4, 5)]
    + ["ce-n1000-corner", "ice-n1000-corner", "sis-n1000-corner"]
    + [
        "nc-ce-unguarded-b4",
        "nc-ce-twobranch",
        "nc-ice-twobranch",
        "nc-fixed-narrow",
        "ro-ice-mixture2-twobranch",
        "ro-sis-twobranch",
    ]
)


def _literal_payload() -> dict[str, object]:
    """Return the payload of the protocol digest, written out here.

    References:
        No mathematical equation is evaluated.

    """
    rows: list[list[object]] = []
    for number, name in enumerate(_LITERAL_UNITS):
        if name.startswith("nc-"):
            role = "negative control"
        elif name.startswith("ro-"):
            role = "report only"
        else:
            role = "calibration"
        method = {
            "nc-ce-unguarded-b4": "ce-unguarded",
            "nc-ce-twobranch": "ce",
            "nc-ice-twobranch": "ice",
            "nc-fixed-narrow": "fixed-narrow",
            "ro-ice-mixture2-twobranch": "ice-mixture2",
            "ro-sis-twobranch": "sis",
        }.get(name, name.split("-")[0])
        problem = {
            "nc-ce-unguarded-b4": "tail-b4",
            "nc-ce-twobranch": "twobranch",
            "nc-ice-twobranch": "twobranch",
            "nc-fixed-narrow": "fixed-tail-b4",
            "ro-ice-mixture2-twobranch": "twobranch",
            "ro-sis-twobranch": "twobranch",
        }.get(name)
        if problem is None:
            problem = "corner" if name.endswith("corner") else f"tail-{name[-2:]}"
        if name == "nc-fixed-narrow":
            size = 2000
        elif "n200" in name:
            size = 200
        else:
            size = 1000
        rows.append([name, role, number, method, problem, size])
    return {
        "units": rows,
        "bases": {"development": 12000000, "validation": 16000000},
        "block": 10000,
        "replicates": 400,
        "z_se": 2.0,
        "nominal": 0.9545,
        "ess_split": 30.0,
        "dimension": 2,
        "corner": [2.5, 3.0],
        "twobranch_level": 3.0,
        "fixed": [4.0, 4.0, 0.5],
        "problems": {
            "corner": ["corner", 0.0],
            "fixed-tail-b4": ["fixed", 4.0],
            "tail-b2": ["tail", 2.0],
            "tail-b3": ["tail", 3.0],
            "tail-b4": ["tail", 4.0],
            "tail-b5": ["tail", 5.0],
            "twobranch": ["twobranch", 3.0],
        },
        "methods": [
            "ce",
            "ice",
            "sis",
            "ce-unguarded",
            "ice-mixture2",
            "fixed-narrow",
        ],
        "verdict_rule": "wilson upper limit below nominal is below 0.9545",
    }


def _digest() -> str:
    """Return the SHA-256 digest of the literal payload.

    References:
        No mathematical equation is evaluated.

    """
    text = json.dumps(_literal_payload(), sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ProtocolTests(unittest.TestCase):
    """The protocol is a table of literals that agrees with its closed forms."""

    def test_digest_matches_the_literal_payload(self) -> None:
        """The digest of the module equals that of the payload written here."""
        self.assertEqual(bench.protocol_fingerprint(), _digest())
        self.assertEqual([u.name for u in bench.UNITS], _LITERAL_UNITS)
        self.assertEqual([u.number for u in bench.UNITS], list(range(29)))

    def test_unit_counts_and_roles(self) -> None:
        """Twenty-three calibration rows, four negative controls, two report-only."""
        roles = [u.role for u in bench.UNITS]
        self.assertEqual(roles.count("calibration"), 23)
        self.assertEqual(roles.count("negative control"), 4)
        self.assertEqual(roles.count("report only"), 2)
        for unit in bench.UNITS:
            self.assertIn(unit.method, bench.METHODS)
            self.assertIn(unit.problem, bench.PROBLEMS)

    def test_seed_blocks_are_disjoint_and_follow_the_formula(self) -> None:
        """Unit ``c``, replicate ``i`` has seed ``base + 10000 c + i``."""
        bench.assert_disjoint_partitions()
        for unit in bench.UNITS:
            for name, base in (("development", 12000000), ("validation", 16000000)):
                block = bench.seed_block(unit, name, 3)
                self.assertEqual(
                    list(block), [base + 10000 * unit.number + i for i in range(3)]
                )
        with self.assertRaises(ValueError):
            bench.seed_block(bench.UNITS[0], "validation", bench.BLOCK + 1)

    def test_power_of_the_rule_is_an_exact_binomial_sum(self) -> None:
        """The figures quoted in the protocol follow from the mass function."""
        m = 400
        refuse = [h for h in range(m + 1) if _wilson(h, m)[1] < 0.9545]
        self.assertEqual(refuse, list(range(max(refuse) + 1)))
        for p, low, high in (
            (0.9545, 0.0284, 0.0286),
            (0.9245, 0.75, 0.76),
            (0.9045, 0.98, 0.99),
            (0.8545, 0.9999, 1.0),
        ):
            exact = sum(math.comb(m, h) * p**h * (1 - p) ** (m - h) for h in refuse)
            self.assertAlmostEqual(bench.power_of_rule(m, p), exact, places=10)
            self.assertTrue(low < exact <= high, (p, exact))
        # The edges the older helper cannot take: coverage exactly 0 or 1.
        self.assertEqual(bench.power_of_rule(m, 0.0), 1.0)
        self.assertEqual(bench.power_of_rule(m, 1.0), 0.0)
        # The chance figures quoted for 23 calibration rows.
        base = bench.power_of_rule(m, 0.9545)
        self.assertAlmostEqual(23 * base, 0.66, places=2)
        self.assertAlmostEqual(1 - (1 - base) ** 23, 0.49, places=2)

    def test_closed_forms_agree_with_quadrature(self) -> None:
        """Exact probabilities equal the Simpson quadrature of the density."""
        for beta in (2.0, 3.0, 4.0, 5.0):
            exact = _normal_tail(beta)
            got = bench.exact_probability(f"tail-b{int(beta)}")
            self.assertAlmostEqual(got, exact, delta=1e-10 * exact)
        self.assertAlmostEqual(
            bench.exact_probability("corner"),
            _normal_tail(2.5) * _normal_tail(3.0),
            delta=1e-10 * bench.exact_probability("corner"),
        )
        self.assertAlmostEqual(
            bench.exact_probability("twobranch"),
            2.0 * _normal_tail(3.0),
            delta=1e-10 * bench.exact_probability("twobranch"),
        )
        self.assertAlmostEqual(
            bench.exact_probability("fixed-tail-b4"),
            _normal_tail(4.0),
            delta=1e-10 * _normal_tail(4.0),
        )
        with self.assertRaises(ValueError):
            bench.exact_probability("nope")

    def test_limit_states_fail_exactly_on_the_stated_sets(self) -> None:
        """``g <= 0`` is the corner, the two half-lines and the half-plane."""
        root2 = math.sqrt(2.0)
        grid = [-3.0 + 0.5 * i for i in range(17)]
        corner = bench.make_limit_state("corner")
        two = bench.make_limit_state("twobranch")
        for beta in (2, 3, 4, 5):
            tail = bench.make_limit_state(f"tail-b{beta}")
            for a in grid:
                for b in grid:
                    if abs((a + b) / root2 - beta) < 1e-9:
                        continue
                    self.assertEqual(
                        tail.standard((a, b)) <= 0.0, (a + b) / root2 >= beta
                    )
        for a in [2.05 + 0.25 * i for i in range(10)]:
            for b in [2.55 + 0.25 * i for i in range(10)]:
                inside = a >= 2.5 and b >= 3.0
                self.assertEqual(corner.standard((a, b)) <= 0.0, inside, (a, b))
        for a in [-4.05 + 0.5 * i for i in range(17)]:
            self.assertEqual(two.standard((a, 0.3)) <= 0.0, abs(a) >= 3.0, a)
        self.assertEqual(corner.dimension, 2)
        self.assertEqual(two.dimension, 2)
        with self.assertRaises(ValueError):
            bench.make_limit_state("fixed-tail-b4")


class ReplicateTests(unittest.TestCase):
    """One replicate does what the protocol says."""

    def test_fixed_narrow_replays_by_hand(self) -> None:
        """The estimate is the weighted mean of the indicator, rewritten here."""
        unit = next(u for u in bench.UNITS if u.name == "nc-fixed-narrow")
        seed = 16_000_000 + 10_000 * unit.number + 3
        record = bench.run_replicate(unit, seed)
        rng = random.Random(seed)
        draws = [rng.gauss(4.0, 0.5) for _ in range(2000)]

        def pdf(x: float, mean: float, sd: float) -> float:
            """Return the normal density."""
            return math.exp(-0.5 * ((x - mean) / sd) ** 2) / (
                sd * math.sqrt(2.0 * math.pi)
            )

        weights = [pdf(x, 0.0, 1.0) / pdf(x, 4.0, 0.5) for x in draws]
        contributions = [
            w if x > 4.0 else 0.0 for x, w in zip(draws, weights, strict=True)
        ]
        mean = math.fsum(contributions) / 2000
        variance = math.fsum((c - mean) ** 2 for c in contributions) / 1999
        self.assertAlmostEqual(record["estimate"], mean, delta=1e-12 * mean)
        self.assertAlmostEqual(
            record["se"], math.sqrt(variance / 2000), delta=1e-9 * record["se"]
        )
        ess = math.fsum(weights) ** 2 / math.fsum(w * w for w in weights)
        self.assertAlmostEqual(record["ess"], ess, delta=1e-9 * ess)
        self.assertTrue(math.isnan(record["failure_ess"]))
        self.assertFalse(record["failed"])
        self.assertEqual(record["evaluations"], 2000)

    def test_library_records_match_the_library_results(self) -> None:
        """A cross-entropy replicate carries the fields of the library result."""
        from uncertis.engineering.reliability import (
            cross_entropy_importance_sampling,
            improved_cross_entropy,
        )

        state = bench.make_limit_state("tail-b3")
        ce_unit = next(u for u in bench.UNITS if u.name == "ce-n200-b3")
        record = bench.run_replicate(ce_unit, 77)
        direct = cross_entropy_importance_sampling(
            state, samples_per_level=200, seed=77
        )
        self.assertEqual(record["estimate"], direct.probability)
        self.assertEqual(record["se"], direct.standard_error)
        self.assertEqual(record["ess"], direct.effective_sample_size)
        self.assertEqual(record["failure_ess"], direct.failure_effective_sample_size)
        self.assertEqual(record["degenerate"], direct.weights_degenerate)
        self.assertEqual(record["converged"], direct.converged)
        self.assertEqual(record["evaluations"], direct.evaluations)
        ice_unit = next(u for u in bench.UNITS if u.name == "ice-n200-b3")
        record = bench.run_replicate(ice_unit, 78)
        ice = improved_cross_entropy(state, samples_per_level=200, seed=78)
        self.assertEqual(record["estimate"], ice.probability)
        self.assertEqual(record["se"], ice.standard_error)
        self.assertEqual(record["degenerate"], ice.weights_heavy_tailed)
        self.assertEqual(record["warnings"], 0)

    def test_a_replicate_is_a_function_of_its_seed(self) -> None:
        """The same seed gives the same record; another seed another estimate."""
        unit = next(u for u in bench.UNITS if u.name == "ce-n200-b2")
        first = bench.run_replicate(unit, 5)
        self.assertEqual(first, bench.run_replicate(unit, 5))
        self.assertNotEqual(first["estimate"], bench.run_replicate(unit, 6)["estimate"])

    def test_unknown_names_are_refused(self) -> None:
        """Unknown units and a zero worker count are refused.

        The harness also records any ``ValueError`` raised inside a replicate,
        including one caused by a misspelt method, as a failed replicate
        (erratum 2 of the decision record, a limit of the frozen protocol); that
        behaviour is not asserted here.
        """
        with self.assertRaises(ValueError):
            bench.run_suite("development", only=["nope"])
        with self.assertRaises(ValueError):
            bench.run_suite("development", only=["ce-n200-b2"], workers=0)

    def test_workers_do_not_change_the_records(self) -> None:
        """Two processes give the summary of one process, apart from wall time."""
        rows1, raw1 = bench.run_suite(
            "development", scale=0.01, only=["nc-fixed-narrow"]
        )
        rows2, raw2 = bench.run_suite(
            "development", scale=0.01, only=["nc-fixed-narrow"], workers=2
        )
        for row in rows1 + rows2:
            row.pop("wall_time_s")
        self.assertEqual(rows1, rows2)
        self.assertEqual(raw1, raw2)


class SummaryTests(unittest.TestCase):
    """The summary of a small synthetic set of records is computed by hand."""

    def test_summary_of_six_records(self) -> None:
        """Hits, misses, ratios, quantiles and the split follow by hand."""
        unit = next(u for u in bench.UNITS if u.name == "ce-n200-b3")
        truth = bench.exact_probability("tail-b3")

        def record(
            est: float,
            se: float,
            ess: float,
            fess: float = math.nan,
            *,
            deg: bool = False,
            conv: bool = True,
            warn: int = 0,
        ) -> dict[str, object]:
            """Return a record with the fields of ``RECORD_KEYS``."""
            return {
                "estimate": est,
                "se": se,
                "ess": ess,
                "failure_ess": fess,
                "degenerate": deg,
                "multiple_regions": False,
                "converged": conv,
                "warnings": warn,
                "evaluations": 3000,
                "failed": False,
            }

        t = truth
        records = [
            record(t * 1.0, 0.1 * t, 80.0, 50.0),  # hit
            record(t * 1.5, 0.1 * t, 60.0, 40.0),  # miss, estimate above truth
            record(t * 0.5, 0.1 * t, 20.0, 10.0, deg=True, warn=1),  # miss below
            record(t * 1.1, 0.2 * t, 90.0, 30.0),  # hit (failure ESS == 30)
            record(t * 0.9, math.inf, 10.0, 5.0, conv=False, warn=2),  # nonfinite
            record(t * 1.0, 0.05 * t, 70.0, math.nan),  # hit, split on ess=70
        ]
        row = bench.summarize_unit(unit, records, 12.5)
        self.assertEqual(row["hits"], 3)
        self.assertEqual(row["coverage"], 0.5)
        lower, upper = _wilson(3, 6)
        self.assertAlmostEqual(row["coverage_wilson_lower"], lower, places=9)
        self.assertAlmostEqual(row["coverage_wilson_upper"], upper, places=9)
        self.assertEqual(row["verdict"], "below 0.9545")
        self.assertTrue(row["flagged_by_coverage"])
        self.assertEqual(row["miss_estimate_below_truth"], 1)
        self.assertEqual(row["miss_estimate_above_truth"], 1)
        self.assertEqual(row["nonfinite_se"], 1)
        self.assertEqual(row["failed"], 0)
        ratios = [1.0, 1.5, 0.5, 1.1, 0.9, 1.0]
        mean = math.fsum(ratios) / 6
        sd = math.sqrt(math.fsum((r - mean) ** 2 for r in ratios) / 5)
        self.assertAlmostEqual(row["mean_relative_error"], mean - 1.0, places=12)
        self.assertAlmostEqual(row["empirical_sd"], sd * t, delta=1e-12 * t)
        self.assertAlmostEqual(
            row["mean_relative_error_in_se_of_mean"],
            (mean - 1.0) / (sd / math.sqrt(6)),
            places=9,
        )
        self.assertAlmostEqual(row["median_estimate_over_truth"], 1.0, places=12)
        ses = [0.1, 0.1, 0.1, 0.2, 0.05]
        mean_se = math.fsum(ses) / 5 * t
        self.assertAlmostEqual(row["mean_reported_se"], mean_se, delta=1e-12 * t)
        self.assertAlmostEqual(row["median_reported_se"], 0.1 * t, delta=1e-12 * t)
        self.assertAlmostEqual(row["mean_se_over_sd"], mean_se / (sd * t), places=9)
        self.assertAlmostEqual(row["median_se_over_sd"], 0.1 / sd, places=9)
        m2 = math.fsum((r - mean) ** 2 for r in ratios) / 6
        m4 = math.fsum((r - mean) ** 4 for r in ratios) / 6
        self.assertAlmostEqual(
            row["sd_relative_se"], math.sqrt((m4 / m2**2 - 1) / 24), places=9
        )
        ess = [80.0, 60.0, 20.0, 90.0, 10.0, 70.0]
        for label, level in (("q05", 0.05), ("q50", 0.5), ("q95", 0.95)):
            self.assertAlmostEqual(
                row[f"ess_{label}"], _quantile7(ess, level), places=9
            )
        fess = [50.0, 40.0, 10.0, 30.0, 5.0]
        self.assertAlmostEqual(row["failure_ess_q50"], _quantile7(fess, 0.5))
        self.assertAlmostEqual(row["share_degenerate_flag"], 1 / 6)
        self.assertAlmostEqual(row["share_unconverged"], 1 / 6)
        self.assertAlmostEqual(row["share_warned"], 2 / 6)
        self.assertEqual(row["evaluations_median"], 3000.0)
        # Split value: failure ESS where finite, else the all-weights size:
        # 50, 40, 10, 30, 5 and 70. At least 30: records 0, 1, 3 and 5 with
        # hits True, False, True, True; below 30: records 2 and 4, both misses.
        self.assertEqual(row["split_high_count"], 4)
        self.assertEqual(row["split_high_hits"], 3)
        self.assertEqual(row["split_low_count"], 2)
        self.assertEqual(row["split_low_hits"], 0)
        self.assertEqual(row["wall_time_s"], 12.5)
        self.assertEqual(row["truth"], bench.exact_probability("tail-b3"))

    def test_failed_records_count_as_misses(self) -> None:
        """A failed replicate has no estimate; it is a miss and is counted."""
        unit = next(u for u in bench.UNITS if u.name == "ce-n200-b3")
        t = bench.exact_probability("tail-b3")
        good = {
            "estimate": t,
            "se": 0.1 * t,
            "ess": 50.0,
            "failure_ess": 20.0,
            "degenerate": False,
            "multiple_regions": False,
            "converged": True,
            "warnings": 0,
            "evaluations": 100,
            "failed": False,
        }
        bad = dict(good)
        bad.update(
            estimate=math.nan,
            se=math.nan,
            ess=math.nan,
            failure_ess=math.nan,
            converged=False,
            evaluations=0,
            failed=True,
        )
        other = dict(good)
        other["estimate"] = 1.1 * t
        third = dict(good)
        third["estimate"] = 1.15 * t
        row = bench.summarize_unit(unit, [good, bad, other, third], 1.0)
        self.assertEqual(row["hits"], 3)
        self.assertEqual(row["failed"], 1)
        self.assertEqual(row["nonfinite_se"], 1)
        self.assertEqual(row["evaluations_median"], 100.0)
        self.assertEqual(row["split_low_count"], 3)


class StoredResultTests(unittest.TestCase):
    """The committed validation record is consistent with the protocol."""

    @classmethod
    def setUpClass(cls) -> None:
        """Load the stored summary and replicate files.

        References:
            No mathematical equation is evaluated.

        """
        stem = f"{STEM}-validation"
        cls.summary = json.loads(
            (RESULTS / f"{stem}-summary.json").read_text(encoding="utf-8")
        )
        cls.replicates = json.loads(
            (RESULTS / f"{stem}-replicates.json").read_text(encoding="utf-8")
        )
        cls.rows = {row["unit"]: row for row in cls.summary["rows"]}

    def test_digest_and_header(self) -> None:
        """Both files carry the digest of the literal protocol, run once."""
        for stored in (self.summary, self.replicates):
            self.assertEqual(stored["protocol_sha256"], _digest())
            self.assertEqual(stored["partition"], "validation")
            self.assertEqual(stored["scale"], 1.0)
        self.assertEqual(len(self.summary["rows"]), 29)
        self.assertEqual(
            sorted(self.replicates["columns_by_unit"]),
            sorted(u.name for u in bench.UNITS),
        )

    def test_rows_follow_from_the_columns(self) -> None:
        """Hits, limits, verdicts, ratios, quantiles and splits are recomputed."""
        for unit in bench.UNITS:
            row = self.rows[unit.name]
            cols = self.replicates["columns_by_unit"][unit.name]
            m = len(cols["estimate"])
            self.assertEqual(m, 400)
            self.assertEqual(row["replicates"], m)
            self.assertEqual(row["role"], unit.role)
            self.assertEqual(row["method"], unit.method)
            self.assertEqual(row["problem"], unit.problem)
            self.assertEqual(row["size"], unit.size)
            # The stored truth comes from ``math.erfc``, whose last bit differs
            # between C libraries: bound it, then use the stored value for
            # every recomputation below.
            truth = row["truth"]
            expected_truth = bench.exact_probability(unit.problem)
            self.assertAlmostEqual(truth, expected_truth, delta=1e-13 * truth)
            est, se = cols["estimate"], cols["se"]
            flags = [
                e is not None and s is not None and abs(e - truth) <= 2.0 * s
                for e, s in zip(est, se, strict=True)
            ]
            hits = sum(flags)
            self.assertEqual(row["hits"], hits)
            self.assertAlmostEqual(row["coverage"], hits / m, places=12)
            lower, upper = _wilson(hits, m)
            self.assertAlmostEqual(row["coverage_wilson_lower"], lower, places=9)
            self.assertAlmostEqual(row["coverage_wilson_upper"], upper, places=9)
            verdict = "below 0.9545" if upper < 0.9545 else "consistent with >= 0.9545"
            self.assertEqual(row["verdict"], verdict)
            self.assertEqual(row["flagged_by_coverage"], upper < 0.9545)
            self.assertEqual(
                row["miss_estimate_below_truth"],
                sum(
                    1
                    for e, s in zip(est, se, strict=True)
                    if e is not None and s is not None and truth - e > 2.0 * s
                ),
            )
            self.assertEqual(
                row["miss_estimate_above_truth"],
                sum(
                    1
                    for e, s in zip(est, se, strict=True)
                    if e is not None and s is not None and e - truth > 2.0 * s
                ),
            )
            self.assertEqual(
                row["hits"]
                + row["miss_estimate_below_truth"]
                + row["miss_estimate_above_truth"]
                + sum(
                    1 for e, s in zip(est, se, strict=True) if s is None or e is None
                ),
                m,
            )
            self.assertEqual(row["nonfinite_se"], sum(1 for s in se if s is None))
            self.assertEqual(row["failed"], sum(1 for f in cols["failed"] if f))
            usable = [e for e in est if e is not None]
            k = len(usable)
            avg = math.fsum(usable) / k
            sd = math.sqrt(math.fsum((e - avg) ** 2 for e in usable) / (k - 1))
            finite_se = [s for s in se if s is not None]
            mean_se = math.fsum(finite_se) / len(finite_se)
            self.assertAlmostEqual(row["empirical_sd"], sd, delta=1e-9 * sd)
            self.assertAlmostEqual(
                row["mean_relative_error"], (avg - truth) / truth, delta=1e-9
            )
            self.assertAlmostEqual(
                row["mean_relative_error_in_se_of_mean"],
                ((avg - truth) / truth) / (sd / truth / math.sqrt(k)),
                delta=1e-7 * max(1.0, abs(row["mean_relative_error_in_se_of_mean"])),
            )
            self.assertAlmostEqual(
                row["median_estimate_over_truth"],
                _quantile7(usable, 0.5) / truth,
                delta=1e-9,
            )
            self.assertAlmostEqual(
                row["mean_reported_se"], mean_se, delta=1e-9 * mean_se
            )
            self.assertAlmostEqual(
                row["median_reported_se"],
                _quantile7(finite_se, 0.5),
                delta=1e-9 * mean_se,
            )
            self.assertAlmostEqual(
                row["mean_se_over_sd"], mean_se / sd, delta=1e-9 * mean_se / sd
            )
            self.assertAlmostEqual(
                row["median_se_over_sd"],
                _quantile7(finite_se, 0.5) / sd,
                delta=1e-9 * mean_se / sd,
            )
            m2 = math.fsum((e - avg) ** 2 for e in usable) / k
            m4 = math.fsum((e - avg) ** 4 for e in usable) / k
            self.assertAlmostEqual(
                row["sd_relative_se"],
                math.sqrt((m4 / m2**2 - 1.0) / (4.0 * k)),
                places=9,
            )
            for column, key in (("ess", "ess"), ("failure_ess", "failure_ess")):
                values = [v for v in cols[column] if v is not None]
                for label, level in (("q05", 0.05), ("q50", 0.5), ("q95", 0.95)):
                    stored = row[f"{key}_{label}"]
                    if values:
                        self.assertAlmostEqual(
                            stored,
                            _quantile7(values, level),
                            delta=1e-9 * _quantile7(values, level),
                        )
                    else:
                        self.assertIsNone(stored)
            self.assertAlmostEqual(
                row["share_degenerate_flag"], sum(cols["degenerate"]) / m, places=12
            )
            self.assertAlmostEqual(
                row["share_multiple_regions_flag"],
                sum(cols["multiple_regions"]) / m,
                places=12,
            )
            self.assertAlmostEqual(
                row["share_unconverged"],
                sum(1 for c in cols["converged"] if not c) / m,
                places=12,
            )
            self.assertAlmostEqual(
                row["share_warned"],
                sum(1 for w in cols["warnings"] if w > 0) / m,
                places=12,
            )
            self.assertAlmostEqual(
                row["evaluations_median"],
                _quantile7(
                    [
                        v
                        for v, f in zip(
                            cols["evaluations"], cols["failed"], strict=True
                        )
                        if not f
                    ],
                    0.5,
                ),
                places=9,
            )
            high, low = [], []
            for flag, ess, fess in zip(
                flags, cols["ess"], cols["failure_ess"], strict=True
            ):
                value = fess if fess is not None else ess
                if value is None:
                    continue
                (high if value >= 30.0 else low).append(flag)
            self.assertEqual(row["split_high_count"], len(high))
            self.assertEqual(row["split_high_hits"], sum(high))
            self.assertEqual(row["split_low_count"], len(low))
            self.assertEqual(row["split_low_hits"], sum(low))
            self.assertEqual(row["split_threshold"], 30.0)

    def test_reported_quantities_are_consistent_with_the_estimators(self) -> None:
        """Structural facts about the stored columns, not expected outcomes."""
        for unit in bench.UNITS:
            cols = self.replicates["columns_by_unit"][unit.name]
            if unit.method == "sis":
                self.assertTrue(all(v is None for v in cols["ess"]))
                self.assertTrue(all(v is None for v in cols["failure_ess"]))
            if unit.method == "fixed-narrow":
                self.assertTrue(all(e == unit.size for e in cols["evaluations"]))
                self.assertTrue(all(c for c in cols["converged"]))
            for ess, fess, est in zip(
                cols["ess"], cols["failure_ess"], cols["estimate"], strict=True
            ):
                if ess is not None:
                    self.assertGreaterEqual(ess, 1.0 - 1e-9)
                if fess is not None:
                    # A failure-weight size is at least one, or zero when no
                    # sample failed (then the estimate is zero too).
                    self.assertTrue(fess >= 1.0 - 1e-9 or (fess == 0.0 and est == 0.0))
            for e, s in zip(cols["estimate"], cols["se"], strict=True):
                if e is not None:
                    self.assertGreaterEqual(e, 0.0)
                if s is not None:
                    self.assertGreaterEqual(s, 0.0)

    def test_negative_control_records_are_labelled(self) -> None:
        """The roles in the summary are the roles of the protocol."""
        names = {
            r["unit"] for r in self.summary["rows"] if r["role"] == "negative control"
        }
        self.assertEqual(
            names,
            {
                "nc-ce-unguarded-b4",
                "nc-ce-twobranch",
                "nc-ice-twobranch",
                "nc-fixed-narrow",
            },
        )

    def test_stored_replicates_reproduce_from_their_seeds(self) -> None:
        """Rerun eight replicates of six units from their seeds.

        The units include a corner problem and a library negative control.

        Estimates are compared with a tolerance that covers drift of the
        floating-point arithmetic between platforms. It cannot absorb a flipped
        stopping decision, which would change the number of levels; such a flip
        is a failure of this test.
        """
        by_name = {u.name: u for u in bench.UNITS}
        for name, count in (
            ("ce-n200-b3", 2),
            ("ice-n200-b3", 1),
            ("sis-n1000-b2", 1),
            ("nc-fixed-narrow", 2),
            ("nc-ce-twobranch", 1),
            ("ice-n1000-corner", 1),
        ):
            unit = by_name[name]
            cols = self.replicates["columns_by_unit"][name]
            for i, seed in enumerate(bench.seed_block(unit, "validation", count)):
                record = bench.run_replicate(unit, seed)
                for key in ("estimate", "se", "ess", "failure_ess"):
                    stored = cols[key][i]
                    if stored is None:
                        self.assertFalse(math.isfinite(record[key]), (name, key))
                    else:
                        self.assertAlmostEqual(
                            record[key],
                            stored,
                            delta=1e-9 * max(abs(stored), 1e-300),
                            msg=f"{name} {key}",
                        )
                self.assertEqual(record["converged"], cols["converged"][i])
                self.assertEqual(record["evaluations"], cols["evaluations"][i])
                self.assertEqual(record["warnings"], cols["warnings"][i])


def _adr_text() -> str:
    """Return the text of the decision record with LF line ends.

    References:
        No mathematical equation is evaluated.

    """
    path = (
        ROOT
        / "docs"
        / "adr"
        / ("ADR-0380-calibration-of-adaptive-importance-sampling-uncertainty.md")
    )
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


def _printed_matches(printed: str, actual: float) -> bool:
    """Return whether ``printed`` is ``actual`` rounded to its own decimals.

    A tie may round either way (a binary value such as 0.9325 is not exactly
    representable), so the test is half a unit in the last printed place.

    References:
        No mathematical equation is evaluated.

    """
    text = printed.strip().lstrip("+")
    decimals = len(text.split(".")[1]) if "." in text else 0
    return abs(float(text) - actual) <= 0.5 * 10.0**-decimals + 1e-9


class QuotedNumberTests(unittest.TestCase):
    """The numbers quoted in the decision record follow from the stored files."""

    @classmethod
    def setUpClass(cls) -> None:
        """Load the record and the stored files.

        References:
            No mathematical equation is evaluated.

        """
        cls.text = _adr_text()
        stem = f"{STEM}-validation"
        cls.rows = {
            r["unit"]: r
            for r in json.loads(
                (RESULTS / f"{stem}-summary.json").read_text(encoding="utf-8")
            )["rows"]
        }
        cls.cols = json.loads(
            (RESULTS / f"{stem}-replicates.json").read_text(encoding="utf-8")
        )["columns_by_unit"]

    def _table_rows(self) -> dict[str, list[str]]:
        """Return the cells of every table row whose first cell is a unit."""
        out: dict[str, list[str]] = {}
        for line in self.text.split("\n"):
            if line.startswith("| ") and not line.startswith("| unit"):
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                if cells[0] in self.rows:
                    out[cells[0]] = cells
        return out

    def test_every_table_cell_matches_the_stored_row(self) -> None:
        """Coverage, limits, verdict, ratios, bias, misses and medians agree."""
        table = self._table_rows()
        self.assertEqual(len(table), 29)
        for unit, cells in table.items():
            row = self.rows[unit]
            self.assertTrue(
                _printed_matches(
                    cells[1 if unit[:2] not in ("nc", "ro") else 2], row["coverage"]
                ),
                (unit, cells),
            )
            offset = 2 if unit[:2] in ("nc", "ro") else 1
            lower, upper = (float(v) for v in cells[offset + 1].strip("[]").split(","))
            self.assertTrue(
                _printed_matches(f"{lower}", row["coverage_wilson_lower"])
                or abs(lower - row["coverage_wilson_lower"]) <= 5.1e-4,
                (unit, cells),
            )
            self.assertLessEqual(abs(upper - row["coverage_wilson_upper"]), 5.1e-4)
            self.assertEqual(
                cells[offset + 2].startswith("below"),
                row["verdict"].startswith("below"),
                unit,
            )
            self.assertTrue(
                _printed_matches(cells[offset + 3], row["mean_se_over_sd"]), unit
            )
            if unit.startswith("sis") or unit == "ro-sis-twobranch":
                pass
            if unit.startswith("sis-"):
                self.assertTrue(
                    _printed_matches(cells[5], row["median_se_over_sd"]), unit
                )
                low, high = (int(v) for v in cells[6].split("/"))
                self.assertEqual(low, row["miss_estimate_below_truth"], unit)
                self.assertEqual(high, row["miss_estimate_above_truth"], unit)
            elif not unit.startswith("ro-sis"):
                bias, size = cells[offset + 4].replace(")", "").split("(")
                self.assertTrue(
                    _printed_matches(bias, 100.0 * row["mean_relative_error"]),
                    (unit, cells),
                )
                self.assertTrue(
                    _printed_matches(size, row["mean_relative_error_in_se_of_mean"]),
                    (unit, cells),
                )
            if unit[:3] in ("ce-", "ice") and unit != "nc-ice-twobranch":
                self.assertTrue(
                    _printed_matches(cells[6], row["failure_ess_q50"]), (unit, cells)
                )

    def test_paragraph_figures_match_the_stored_files(self) -> None:
        """Ranges, counts, ratios and splits quoted in the prose are recomputed."""
        rows = self.rows
        ce = [
            r
            for r in rows.values()
            if r["method"] == "ce" and r["role"] == "calibration"
        ]
        ice_tail = [
            r
            for r in rows.values()
            if r["method"] == "ice" and r["problem"].startswith("tail")
        ]
        sis = [rows[f"sis-n1000-b{b}"] for b in (2, 3, 4, 5)] + [
            rows["sis-n1000-corner"]
        ]
        checks: list[tuple[str, float, float]] = [
            ("0.932 to 0.963", min(r["coverage"] for r in ce), 0.932),
            ("0.932 to 0.963", max(r["coverage"] for r in ce), 0.963),
            ("0.938 to 0.968", min(r["coverage"] for r in ice_tail), 0.938),
            ("0.938 to 0.968", max(r["coverage"] for r in ice_tail), 0.968),
            ("0.97 to 1.08", min(r["mean_se_over_sd"] for r in ce), 0.97),
            ("0.97 to 1.08", max(r["mean_se_over_sd"] for r in ce), 1.08),
            ("0.94 to 1.07", min(r["mean_se_over_sd"] for r in ice_tail), 0.94),
            ("0.94 to 1.07", max(r["mean_se_over_sd"] for r in ice_tail), 1.07),
            (
                "0.032 to 0.038",
                min(
                    r["sd_relative_se"]
                    for r in rows.values()
                    if r["method"] in ("ce", "ice") and r["role"] == "calibration"
                ),
                0.032,
            ),
            (
                "0.032 to 0.038",
                max(
                    r["sd_relative_se"]
                    for r in rows.values()
                    if r["method"] in ("ce", "ice") and r["role"] == "calibration"
                ),
                0.038,
            ),
            ("+0.6 to +3.6", min(100 * r["mean_relative_error"] for r in sis), 0.6),
            ("+0.6 to +3.6", max(100 * r["mean_relative_error"] for r in sis), 3.6),
            (
                "falls to 0.917",
                rows["sis-n1000-b5"]["median_estimate_over_truth"],
                0.917,
            ),
        ]
        for fragment, actual, shown in checks:
            self.assertIn(fragment, self.text)
            self.assertTrue(_printed_matches(f"{shown}", actual), (fragment, actual))
        # Lists of five sequential rows, mean, median and root mean square SE / SD.
        mean_list = ", ".join(f"{r['mean_se_over_sd']:.2f}" for r in sis[:4])
        self.assertIn(mean_list.rsplit(", ", 1)[0], self.text.replace(" and", ","))
        for r, shown in zip(sis, ("0.92", "0.98", "0.91", "0.87", "0.94"), strict=True):
            se = [v for v in self.cols[r["unit"]]["se"] if v is not None]
            rms = math.sqrt(math.fsum(v * v for v in se) / len(se))
            self.assertTrue(_printed_matches(shown, rms / r["empirical_sd"]), r["unit"])
        self.assertIn(
            "0.92 vs 0.91, 0.98 vs 0.94, 0.91 vs 0.84, 0.87 vs 0.76", self.text
        )
        # Cost and ratio sentences.
        for a, b in (
            ("ice-n1000-b2", "ce-n1000-b2"),
            ("ice-n1000-b3", "ce-n1000-b3"),
            ("ice-n1000-b4", "ce-n1000-b4"),
            ("ice-n1000-b5", "ce-n1000-b5"),
        ):
            self.assertTrue(
                0.79 - 5e-3
                <= rows[a]["empirical_sd"] / rows[b]["empirical_sd"]
                <= 0.92 + 5e-3
            )
        ratios = [
            rows[f"ice-n1000-b{b}"]["evaluations_median"]
            / rows[f"ce-n1000-b{b}"]["evaluations_median"]
            for b in (2, 3, 4, 5)
        ]
        for got, shown in zip(ratios, ("1.0", "1.33", "1.25", "1.2"), strict=True):
            self.assertTrue(_printed_matches(shown, got))
        for name in ("ce-n200-b2", "ice-n200-b5", "ice-n1000-b5", "ce-n1000-b5"):
            self.assertIn(name, rows)
        self.assertEqual(rows["ice-n200-b5"]["evaluations_median"], 1200.0)
        self.assertEqual(rows["ice-n1000-b2"]["evaluations_median"], 3000.0)
        self.assertEqual(rows["ice-n1000-b5"]["evaluations_median"], 6000.0)
        self.assertEqual(rows["ce-n1000-b5"]["evaluations_median"], 5000.0)

    def test_counts_and_splits_quoted_in_the_prose(self) -> None:
        """Convergence and effective-size subgroups are recomputed from the columns."""

        def subgroup(unit: str, key: str, value: object) -> tuple[int, int]:
            problem = self.rows[unit]["truth"]
            c = self.cols[unit]
            idx = [i for i in range(400) if c[key][i] == value]
            hits = sum(
                1
                for i in idx
                if c["se"][i] is not None
                and abs(c["estimate"][i] - problem) <= 2.0 * c["se"][i]
            )
            return len(idx), hits

        self.assertEqual(subgroup("ice-n1000-corner", "converged", True), (366, 333))
        self.assertEqual(subgroup("ice-n1000-corner", "converged", False), (34, 30))
        self.assertEqual(subgroup("nc-ice-twobranch", "converged", True), (209, 192))
        self.assertEqual(subgroup("nc-ice-twobranch", "converged", False), (191, 181))
        self.assertEqual(subgroup("nc-ce-twobranch", "converged", True), (52, 0))
        for unit, high, low in (
            ("ce-n200-b5", (178, 181), (198, 219)),
            ("ce-n200-b4", (345, 355), (40, 45)),
            ("ice-n200-b5", (377, 389), (8, 11)),
            ("nc-ce-twobranch", (0, 58), (273, 342)),
            ("ce-n200-b3", None, (4, 4)),
            ("ice-n200-b3", None, (1, 1)),
            ("ice-n200-b4", None, (4, 4)),
        ):
            row = self.rows[unit]
            if high is not None:
                self.assertEqual(
                    (row["split_high_hits"], row["split_high_count"]), high
                )
            self.assertEqual((row["split_low_hits"], row["split_low_count"]), low)
        zero = sum(1 for e in self.cols["nc-ce-unguarded-b4"]["estimate"] if e == 0.0)
        self.assertEqual(zero, 287)
        self.assertEqual(self.rows["nc-ce-unguarded-b4"]["split_low_count"], 309)
        # The pooled post-hoc count of ce-n200-b3: validation 373, development 95,
        # guide example 92 (seeds 0 to 99, recomputed in the guide block).
        dev = json.loads(
            (RESULTS / f"{STEM}-development-summary.json").read_text(encoding="utf-8")
        )
        dev_hits = next(r["hits"] for r in dev["rows"] if r["unit"] == "ce-n200-b3")
        self.assertEqual(dev_hits, 95)
        self.assertEqual(self.rows["ce-n200-b3"]["hits"], 373)
        self.assertIn("560 of 600", self.text)
        lower, upper = _wilson(560, 600)
        self.assertTrue(_printed_matches("0.910", lower))
        self.assertTrue(_printed_matches("0.951", upper))


class DevelopmentRecordTests(unittest.TestCase):
    """The development summary carries the same digest and fewer replicates."""

    def test_header(self) -> None:
        """The development run used the development seeds at a quarter scale."""
        stored = json.loads(
            (RESULTS / f"{STEM}-development-summary.json").read_text(encoding="utf-8")
        )
        self.assertEqual(stored["partition"], "development")
        self.assertEqual(stored["scale"], 0.25)
        self.assertEqual(stored["protocol_sha256"], _digest())
        self.assertEqual(len(stored["rows"]), 29)
        for row in stored["rows"]:
            self.assertEqual(row["replicates"], 100)


if __name__ == "__main__":
    unittest.main()
