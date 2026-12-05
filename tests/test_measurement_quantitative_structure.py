"""Tests for empirical checks of additive conjoint structure (experimental).

Counts are compared with tables whose violations are counted by hand (the
reasoning is in each docstring); the noise-only assessment is checked against
a closed form for a two by two table within four Monte Carlo standard errors
with fixed seeds. The ordinal-flip table of fixture FX-02-ORDINAL-FLIP of the
measurement roadmap is used for ties and for invariance under a strictly
increasing relabelling.

References:
    [REF-KRANTZ-LUCE-SUPPES-TVERSKY-1971], [REF-LUCE-TUKEY-1964],
    [REF-MICHELL-1997].

"""

from __future__ import annotations

import math
import random
import unittest
from statistics import NormalDist

from uncertis.measurement import (
    INTERVAL_STRUCTURE_STATEMENT,
    additive_fit,
    assess_additivity,
    conjoint_report,
    double_cancellation_count,
    independence_count,
    monotonicity_count,
    simulate_additive_violations,
    thomsen_count,
)

ADDITIVE = [[1, 2, 3], [2, 3, 4], [3, 4, 5]]
# Strictly increasing in both factors, so independence and monotonicity hold,
# but row 1 - row 0 = (2, 2, 3) while row 2 - row 1 = (2, 2, 2).
INTERACTION = [[0, 2, 3], [2, 4, 6], [4, 6, 8]]
FLIP_A, FLIP_B = [1, 1, 5], [2, 2, 2]
FLIP_MAP = {1: 1, 2: 2, 5: 3}


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


class IndependenceTests(unittest.TestCase):
    """EQ-MEAS-QS-001 on tables counted by hand."""

    def test_two_by_two_reversal(self) -> None:
        """``[[1,2],[2,1]]``: rows swap order between the columns, and so do columns.

        Column 0 has row 0 < row 1 (1 < 2) and column 1 has row 0 > row 1 (2 > 1):
        one row reversal. Row 0 has column 0 < column 1 and row 1 the opposite:
        one column reversal. There is one instance per factor.
        """
        r = independence_count([[1, 2], [2, 1]])
        self.assertEqual(
            (r.row_reversals, r.column_reversals, r.n_instances), (1, 1, 1)
        )
        self.assertEqual((r.row_tie_mismatches, r.column_tie_mismatches), (0, 0))

    def test_additive_tables_have_no_violations(self) -> None:
        """Exactly additive tables, integer or real, have zero violations."""
        self.assertEqual(independence_count(ADDITIVE).reversals, 0)
        rng = random.Random(11)
        for _ in range(20):
            phi = [rng.uniform(-3, 3) for _ in range(4)]
            psi = [rng.uniform(-3, 3) for _ in range(5)]
            table = [[a + b for b in psi] for a in phi]
            report = conjoint_report(table)
            self.assertEqual(report.independence.reversals, 0)
            self.assertEqual(report.double_cancellation.n_violations, 0)
            self.assertEqual(report.thomsen.n_violations, 0)

    def test_fx_02_ordinal_flip_ties_and_relabelling(self) -> None:
        """FX-02-ORDINAL-FLIP: the table A=[1,1,5], B=[2,2,2] counted by hand.

        Columns 0 and 1 have A < B and column 2 has A > B, so the pairs of
        columns (0, 2) and (1, 2) are two strict row reversals. Row A has
        1 < 5 where row B has 2 = 2, between columns (0, 2) and (1, 2): two
        tie mismatches for the column factor. The stored means flip under the
        relabelling 5 -> 3 while every count is unchanged.
        """
        table = [FLIP_A, FLIP_B]
        mapped = [[FLIP_MAP[v] for v in FLIP_A], [FLIP_MAP[v] for v in FLIP_B]]
        for t in (table, mapped):
            r = independence_count(t)
            self.assertEqual(
                (
                    r.row_reversals,
                    r.row_tie_mismatches,
                    r.column_reversals,
                    r.column_tie_mismatches,
                    r.n_instances,
                ),
                (2, 0, 0, 2, 3),
            )

        def mean(values: list[float]) -> float:
            """Return the arithmetic mean.

            References:
                [REF-UNCERTIS-VALIDATION]. Evaluates ``sum(v) / n``.

            """
            return sum(values) / len(values)

        mapped_a = [FLIP_MAP[v] for v in FLIP_A]
        for actual, text in (
            (mean(FLIP_A), "2.33333"),
            (mean(FLIP_B), "2"),
            (mean(mapped_a), "1.66667"),
        ):
            self.assertLessEqual(abs(actual - float(text)), half_unit(text))
        self.assertGreater(mean(FLIP_A), mean(FLIP_B))
        self.assertLess(mean(mapped_a), mean(FLIP_B))

    def test_tolerance_turns_small_gaps_into_ties(self) -> None:
        """A tolerance larger than the gap makes the reversal a tie mismatch."""
        table = [[1.0, 2.0], [1.2, 1.0]]
        self.assertEqual(independence_count(table).row_reversals, 1)
        r = independence_count(table, tolerance=0.25)
        self.assertEqual(r.row_reversals, 0)
        self.assertEqual(r.row_tie_mismatches, 1)


class MonotonicityTests(unittest.TestCase):
    """EQ-MEAS-QS-001: monotonicity in the declared order."""

    def test_counts_by_hand(self) -> None:
        """``[[1,2],[2,1]]``: column 1 falls down, row 1 falls along."""
        up = monotonicity_count([[1, 2], [2, 1]])
        self.assertEqual(
            (
                up.row_violations,
                up.column_violations,
                up.row_instances,
                up.column_instances,
            ),
            (1, 1, 2, 2),
        )
        down = monotonicity_count([[1, 2], [2, 1]], direction="decreasing")
        self.assertEqual((down.row_violations, down.column_violations), (1, 1))
        clean = monotonicity_count(ADDITIVE)
        self.assertEqual((clean.row_violations, clean.column_violations), (0, 0))
        reverse = monotonicity_count(ADDITIVE, direction="decreasing")
        self.assertEqual((reverse.row_violations, reverse.column_violations), (9, 9))

    def test_bad_direction(self) -> None:
        """An unknown direction is refused."""
        with self.assertRaises(ValueError):
            monotonicity_count(ADDITIVE, direction="up")  # type: ignore[arg-type]


class CancellationTests(unittest.TestCase):
    """EQ-MEAS-QS-002 and EQ-MEAS-QS-003."""

    def test_instance_count_and_additive_pass(self) -> None:
        """Three by three has 6 x 6 = 36 ordered instances; additive passes."""
        dc = double_cancellation_count(ADDITIVE)
        self.assertEqual(dc.n_instances, 36)
        self.assertGreater(dc.n_applicable, 0)
        self.assertEqual(dc.n_violations, 0)
        th = thomsen_count(ADDITIVE)
        self.assertGreater(th.n_applicable, 0)
        self.assertEqual(th.n_violations, 0)

    def test_interaction_table_one_double_cancellation_violation(self) -> None:
        """``INTERACTION`` violates double cancellation exactly once, by hand.

        Rows (a, b, c) = (0, 1, 2), columns (p, q, r) = (0, 1, 2):
        y[0][1] = 2 >= y[1][0] = 2 and y[1][2] = 6 >= y[2][1] = 6, but
        y[0][2] = 3 < y[2][0] = 4. The reversed instance ((2, 1, 0), (2, 1, 0))
        has premises 6 >= 6 and 2 >= 2 and conclusion 4 >= 3, which holds as
        an inequality, so it is no violation. Every other applicable instance
        is satisfied (checked by the enumeration; independence and
        monotonicity both hold for this table).
        """
        report = conjoint_report(INTERACTION)
        self.assertEqual(report.independence.reversals, 0)
        self.assertEqual(
            (report.monotonicity.row_violations, report.monotonicity.column_violations),
            (0, 0),
        )
        dc = report.double_cancellation
        self.assertEqual(dc.n_violations, 1)
        self.assertEqual(dc.violations, (((0, 1, 2), (0, 1, 2)),))
        self.assertEqual(report.statement, INTERVAL_STRUCTURE_STATEMENT)

    def test_interaction_table_thomsen_violations(self) -> None:
        """The two equalities of the table give two Thomsen violations.

        The premises are equalities of cells (2 at (0,1) and (1,0), 6 at (1,2)
        and (2,1)). The instance ((0,1,2), (0,1,2)) ends with 3 = 4 (false) and
        the reversed one ((2,1,0), (2,1,0)) with 4 = 3 (false).
        """
        th = thomsen_count(INTERACTION)
        self.assertEqual(th.n_violations, 2)
        self.assertEqual(
            th.violations,
            (((0, 1, 2), (0, 1, 2)), ((2, 1, 0), (2, 1, 0))),
        )

    def test_invariance_under_strictly_increasing_maps(self) -> None:
        """Order-based counts are unchanged by a strictly increasing relabelling."""
        for table in (ADDITIVE, INTERACTION):
            mapped = [[v**3 + 10 * v + 1 for v in row] for row in table]
            a, b = conjoint_report(table), conjoint_report(mapped)
            self.assertEqual(a.independence, b.independence)
            self.assertEqual(a.double_cancellation, b.double_cancellation)
            self.assertEqual(a.thomsen, b.thomsen)

    def test_small_tables_are_refused_or_skipped(self) -> None:
        """Two levels per factor cannot test cancellation."""
        with self.assertRaises(ValueError):
            double_cancellation_count([[1, 2], [3, 4]])
        report = conjoint_report([[1, 2], [3, 4]])
        self.assertIsNone(report.double_cancellation)
        self.assertIsNone(report.thomsen)

    def test_invalid_tables(self) -> None:
        """Ragged, tiny, huge and non-finite tables are refused."""
        for bad in (
            [[1, 2], [3]],
            [[1, 2]],
            [[1], [2]],
            [[1, math.nan], [2, 3]],
            [[0.0] * 13 for _ in range(13)],
        ):
            with self.assertRaises(ValueError):
                independence_count(bad)
        with self.assertRaises(ValueError):
            independence_count(ADDITIVE, tolerance=-1.0)


class NoiseOnlyTests(unittest.TestCase):
    """EQ-MEAS-QS-004: violations produced by the declared noise alone."""

    def test_two_by_two_closed_form(self) -> None:
        """Reversals ``2 q (1 - q)`` per factor, ``q = Phi(gap / (s sqrt 2))``."""
        phi, psi, s = (0.0, 0.5), (0.0, 1.0), 1.0
        cdf = NormalDist().cdf
        exact = sum(
            2.0 * cdf(g / (s * math.sqrt(2.0))) * (1.0 - cdf(g / (s * math.sqrt(2.0))))
            for g in (0.5, 1.0)
        )
        null = simulate_additive_violations(
            phi, psi, s, n_replications=4000, seed=20261202
        )
        self.assertGreater(null.mcse_reversals, 0.0)
        self.assertLess(abs(null.mean_reversals - exact), 4.0 * null.mcse_reversals)
        self.assertEqual(null.double_cancellation, ())
        self.assertTrue(math.isnan(null.mean_double_cancellation))

    def test_small_noise_produces_none(self) -> None:
        """With noise far below the effect gaps no violation occurs."""
        null = simulate_additive_violations(
            (0.0, 1.0, 2.0), (0.0, 1.5, 3.0), 1e-6, n_replications=50, seed=1
        )
        self.assertEqual(sum(null.reversals), 0)
        self.assertEqual(sum(null.double_cancellation), 0)

    def test_noise_produces_violations_and_is_reproducible(self) -> None:
        """Large noise makes violations common; the seed fixes the result."""
        args = ((0.0, 0.3, 0.6), (0.0, 0.3, 0.6), 1.0)
        a = simulate_additive_violations(*args, n_replications=300, seed=5)
        b = simulate_additive_violations(*args, n_replications=300, seed=5)
        c = simulate_additive_violations(*args, n_replications=300, seed=6)
        self.assertEqual(a, b)
        self.assertNotEqual(a.reversals, c.reversals)
        self.assertGreater(a.mean_reversals, 1.0)
        self.assertGreater(a.mean_double_cancellation, 0.5)

    def test_strict_ties_count_at_least_as_much(self) -> None:
        """Coarse rounding creates ties; the strict count dominates each replicate."""
        args = ((0.0, 0.4, 0.8), (0.0, 0.4, 0.8), 0.3)
        weak = simulate_additive_violations(*args, n_replications=100, seed=3, step=1.0)
        strict = simulate_additive_violations(
            *args, n_replications=100, seed=3, step=1.0, ties="strict"
        )
        self.assertTrue(
            all(s >= w for s, w in zip(strict.reversals, weak.reversals, strict=True))
        )
        self.assertGreater(sum(strict.reversals), sum(weak.reversals))

    def test_additive_fit_by_hand(self) -> None:
        """The fit is exact for an additive table and has the stated residual rms."""
        fit = additive_fit(ADDITIVE)
        self.assertAlmostEqual(fit.residual_rms, 0.0, delta=1e-12)
        self.assertAlmostEqual(fit.grand_mean, 3.0, delta=1e-12)
        self.assertAlmostEqual(sum(fit.row_effects), 0.0, delta=1e-12)
        fit2 = additive_fit(INTERACTION)
        rows = [sum(r) / 3 for r in INTERACTION]
        cols = [sum(INTERACTION[i][j] for i in range(3)) / 3 for j in range(3)]
        grand = sum(rows) / 3
        ss = sum(
            (INTERACTION[i][j] - rows[i] - cols[j] + grand) ** 2
            for i in range(3)
            for j in range(3)
        )
        self.assertAlmostEqual(fit2.residual_rms, math.sqrt(ss / 4.0), delta=1e-12)

    def test_assessment_separates_interaction_from_noise(self) -> None:
        """A noisy additive table is not flagged; a strong interaction is."""
        rng = random.Random(42)
        noisy = [[i + j + rng.gauss(0.0, 0.3) for j in range(3)] for i in range(3)]
        ok = assess_additivity(noisy, 0.3, n_replications=300, seed=9)
        self.assertGreater(ok.p_reversals, 0.05)
        self.assertGreater(ok.p_double_cancellation, 0.05)
        crossed = [[1.0, 3.0, 2.0], [3.0, 1.0, 2.0], [2.0, 2.0, 5.0]]
        bad = assess_additivity(crossed, 0.1, n_replications=300, seed=9)
        self.assertEqual(bad.observed_reversals, independence_count(crossed).reversals)
        self.assertGreater(bad.observed_reversals, 0)
        self.assertLessEqual(bad.p_reversals, 0.02)
        self.assertGreater(bad.residual_rms, 0.1)
        self.assertEqual(bad.statement, INTERVAL_STRUCTURE_STATEMENT)
        again = assess_additivity(crossed, 0.1, n_replications=300, seed=9)
        self.assertEqual(again, bad)

    def test_refusals(self) -> None:
        """Bad noise, replications, step and ties are refused."""
        with self.assertRaises(ValueError):
            simulate_additive_violations((0.0, 1.0), (0.0, 1.0), 0.0)
        with self.assertRaises(ValueError):
            simulate_additive_violations((0.0, 1.0), (0.0, 1.0), 1.0, n_replications=0)
        with self.assertRaises(ValueError):
            simulate_additive_violations((0.0, 1.0), (0.0, 1.0), 1.0, step=0.0)
        with self.assertRaises(ValueError):
            simulate_additive_violations((0.0, 1.0), (0.0, 1.0), 1.0, ties="x")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            simulate_additive_violations((0.0,), (0.0, 1.0), 1.0)


if __name__ == "__main__":
    unittest.main()
