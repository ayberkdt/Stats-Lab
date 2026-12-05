"""Tests for blocked and Latin-square plans, protocol records and the audit.

The roadmap (``docs/research/measurement-roadmap/07_*.md``) has no numeric
fixture for these plans, so the oracles are exact: the Latin-square analysis
of variance is compared with a 3 x 3 example worked by hand below (and with
the closed form ``P(F > f) = 1 / (1 + f)`` of an F(2, 2) variable), and the
digest is recomputed here with ``hashlib`` and ``json`` independently of the
module. The uniformity check is a seeded Monte Carlo comparison within a few
standard errors, never an expected value.

Hand computation (rows 1-3, columns 1-3, treatments A, B, C)::

    square      response          row sums 30, 29, 31
    A B C       8 10 12           column sums 31, 29, 30
    B C A       9 13  7           treatment sums A 21, B 30, C 39
    C A B      14  6 11           G = 90, N = 9, G^2 / N = 900
    SS_rows = (900 + 841 + 961) / 3 - 900 = 2/3
    SS_cols = (961 + 841 + 900) / 3 - 900 = 2/3
    SS_trt  = (441 + 900 + 1521) / 3 - 900 = 54
    sum y^2 = 960, SS_total = 60, SS_error = 60 - 54 - 4/3 = 14/3 on 2 df
    MS_trt = 27, MS_error = 7/3, F = 81/7, p = 1 / (1 + 81/7) = 7/88

References:
    [REF-MONTGOMERY-2017], [REF-NIST-FIPS-180-4], [EQ-MEAS-DOE-011],
    [EQ-MEAS-DOE-012], [EQ-MEAS-DOE-013], [EQ-MEAS-DOE-014].

"""

from __future__ import annotations

import hashlib
import json
import math
import unittest
from collections import Counter

from uncertis.measurement.design import (
    ExperimentProtocol,
    ProtocolFactor,
    RandomizationRecord,
    analyze_latin_square,
    audit_randomization,
    cyclic_latin_square,
    is_complete_block,
    is_latin_square,
    randomized_complete_block,
    randomized_latin_square,
    reproduce_randomization,
)

SQUARE = [["A", "B", "C"], ["B", "C", "A"], ["C", "A", "B"]]
RESPONSE = [[8, 10, 12], [9, 13, 7], [14, 6, 11]]


def independent_digest(record: RandomizationRecord) -> str:
    """Recompute the SHA-256 of a record with the standard library only.

    Args:
        record: The record.

    Returns:
        Hexadecimal digest of the canonical JSON of its content.

    References:
        [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

    """
    content = record.to_dict()
    del content["digest"]
    text = json.dumps(
        content, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class LatinSquareTests(unittest.TestCase):
    """Cyclic and randomized Latin squares."""

    def test_cyclic_square_is_latin_and_standard(self) -> None:
        """The cyclic square has first row and column 0..n-1.

        References:
            [EQ-MEAS-DOE-012]. No mathematical equation is evaluated.

        """
        for n in range(2, 10):
            sq = cyclic_latin_square(n)
            self.assertTrue(is_latin_square(sq))
            self.assertEqual(sq[0], tuple(range(n)))
            self.assertEqual(tuple(r[0] for r in sq), tuple(range(n)))
        self.assertEqual(cyclic_latin_square(3), ((0, 1, 2), (1, 2, 0), (2, 0, 1)))

    def test_non_latin_squares_are_rejected(self) -> None:
        """Repeated symbols in a column, ragged and empty input fail.

        References:
            [EQ-MEAS-DOE-012]. No mathematical equation is evaluated.

        """
        self.assertFalse(is_latin_square([["A", "B"], ["A", "B"]]))
        self.assertFalse(is_latin_square([["A", "B", "C"], ["B", "A"]]))
        self.assertFalse(is_latin_square([["A", "A"], ["A", "A"]]))
        self.assertFalse(is_latin_square([]))

    def test_randomized_square_is_latin_for_many_seeds(self) -> None:
        """Every seed gives a Latin square built from the stored permutations.

        References:
            [EQ-MEAS-DOE-012].

        """
        for n in (2, 3, 4, 5, 6, 8):
            for seed in range(25):
                plan = randomized_latin_square(n, seed)
                self.assertTrue(is_latin_square(plan.square))
                base = cyclic_latin_square(n)
                for i in range(n):
                    for j in range(n):
                        k = plan.symbol_permutation[
                            base[plan.row_permutation[i]][plan.column_permutation[j]]
                        ]
                        self.assertEqual(plan.square[i][j], plan.symbols[k])

    def test_seed_determinism_and_variation(self) -> None:
        """The same seed reproduces the square; different seeds vary it.

        References:
            [EQ-MEAS-DOE-012], [EQ-MEAS-DOE-014]. No mathematical equation
            is evaluated.

        """
        a = randomized_latin_square(5, 42)
        b = randomized_latin_square(5, 42)
        self.assertEqual(a.square, b.square)
        self.assertEqual(a.record.digest, b.record.digest)
        squares = {randomized_latin_square(5, s).square for s in range(12)}
        self.assertGreater(len(squares), 6)
        with self.assertRaises(TypeError):
            randomized_latin_square(4, None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            randomized_latin_square(1, 0)
        with self.assertRaises(ValueError):
            randomized_latin_square(["A", "A", "B"], 0)

    def test_named_symbols_are_used(self) -> None:
        """Labels given by the caller appear in the square.

        References:
            [EQ-MEAS-DOE-012]. No mathematical equation is evaluated.

        """
        plan = randomized_latin_square(["low", "mid", "high"], 3)
        self.assertEqual(
            {s for row in plan.square for s in row}, {"low", "mid", "high"}
        )

    def test_hand_computed_latin_square_anova(self) -> None:
        """The 3 x 3 example worked in the module docstring (hand oracle).

        References:
            [EQ-MEAS-DOE-013].

        """
        a = analyze_latin_square(SQUARE, RESPONSE)
        self.assertEqual(a.row_sums, (30.0, 29.0, 31.0))
        self.assertEqual(a.column_sums, (31.0, 29.0, 30.0))
        self.assertEqual(a.treatment_sums, (21.0, 30.0, 39.0))
        self.assertEqual(a.treatments, ("A", "B", "C"))
        self.assertAlmostEqual(a.grand_mean, 10.0, places=14)
        for actual, expected in (
            (a.ss_rows, 2.0 / 3.0),
            (a.ss_columns, 2.0 / 3.0),
            (a.ss_treatments, 54.0),
            (a.ss_error, 14.0 / 3.0),
            (a.ss_total, 60.0),
            (a.ms_treatments, 27.0),
            (a.ms_error, 7.0 / 3.0),
            (a.f_treatments, 81.0 / 7.0),
            (a.p_value, 7.0 / 88.0),
        ):
            self.assertAlmostEqual(actual / expected, 1.0, delta=1e-12)
        self.assertEqual(
            (a.df_rows, a.df_columns, a.df_treatments, a.df_error), (2, 2, 2, 2)
        )

    def test_additive_response_has_no_error_and_analytic_ss(self) -> None:
        """A noiseless additive response on a randomized square has SS_E = 0.

        References:
            [EQ-MEAS-DOE-013].

        """
        plan = randomized_latin_square(5, 9)
        rows = [1.0, -2.0, 0.5, 3.0, 0.0]
        cols = [0.25, 1.0, -1.0, 2.0, -0.5]
        trt = {"T1": 4.0, "T2": -1.0, "T3": 0.0, "T4": 2.5, "T5": 1.5}
        y = [
            [10.0 + rows[i] + cols[j] + trt[plan.square[i][j]] for j in range(5)]
            for i in range(5)
        ]
        a = analyze_latin_square(plan.square, y)
        mean_t = sum(trt.values()) / 5
        expected = 5 * sum((v - mean_t) ** 2 for v in trt.values())
        self.assertAlmostEqual(a.ss_treatments / expected, 1.0, delta=1e-12)
        self.assertLess(a.ss_error, 1e-20)
        self.assertLess(a.p_value, 1e-12)

    def test_analysis_refusals(self) -> None:
        """Order 2, non-Latin input and shape mismatch are refused.

        References:
            [EQ-MEAS-DOE-013]. No mathematical equation is evaluated.

        """
        with self.assertRaises(ValueError):
            analyze_latin_square([["A", "B"], ["B", "A"]], [[1, 2], [3, 4]])
        with self.assertRaises(ValueError):
            analyze_latin_square([["A", "B", "C"]] * 3, RESPONSE)
        with self.assertRaises(ValueError):
            analyze_latin_square(SQUARE, [[1, 2, 3], [4, 5, 6]])
        with self.assertRaises(ValueError):
            analyze_latin_square(SQUARE, [[1, 2, 3], [4, 5, 6], [7, 8, math.inf]])


class BlockPlanTests(unittest.TestCase):
    """Randomized complete block plans."""

    def test_complete_blocks_and_replicates(self) -> None:
        """Every block holds every treatment ``r`` times.

        References:
            [EQ-MEAS-DOE-011]. No mathematical equation is evaluated.

        """
        plan = randomized_complete_block(
            ["A", "B", "C", "D"], ["d1", "d2", "d3"], 5, replicates=2
        )
        self.assertEqual(len(plan.runs), 24)
        self.assertTrue(is_complete_block(plan.runs, plan.blocks, plan.treatments))
        self.assertEqual([r.position for r in plan.runs], list(range(24)))
        counts = Counter((r.block, r.treatment) for r in plan.runs)
        self.assertEqual(set(counts.values()), {2})
        self.assertEqual(plan.to_rows()[0]["position"], 0)

    def test_incomplete_plan_is_detected(self) -> None:
        """Dropping a run breaks completeness.

        References:
            [EQ-MEAS-DOE-011]. No mathematical equation is evaluated.

        """
        plan = randomized_complete_block(["A", "B"], ["d1", "d2"], 1)
        self.assertFalse(
            is_complete_block(plan.runs[:-1], plan.blocks, plan.treatments)
        )

    def test_seed_determinism_and_block_independence(self) -> None:
        """Adding a block leaves the earlier blocks' orders unchanged.

        References:
            [EQ-MEAS-DOE-011], [EQ-MEAS-DOE-014]. No mathematical equation
            is evaluated.

        """
        one = randomized_complete_block(["A", "B", "C", "D"], ["d1", "d2"], 11)
        two = randomized_complete_block(["A", "B", "C", "D"], ["d1", "d2", "d3"], 11)
        again = randomized_complete_block(["A", "B", "C", "D"], ["d1", "d2"], 11)
        self.assertEqual(one.runs, again.runs)
        self.assertEqual(one.runs, two.runs[: len(one.runs)])
        other = randomized_complete_block(["A", "B", "C", "D"], ["d1", "d2"], 12)
        self.assertNotEqual(one.runs, other.runs)

    def test_within_block_orders_are_uniform(self) -> None:
        """Seeded Monte Carlo: each of the 6 orders of 3 treatments is 1/6.

        An independent check within 5 standard errors, not an expected value.

        References:
            [EQ-MEAS-DOE-011], [REF-FISHER-1930].

        """
        blocks = [f"b{k}" for k in range(3000)]
        plan = randomized_complete_block(["A", "B", "C"], blocks, 2024)
        orders = Counter(
            "".join(r.treatment for r in plan.runs[3 * k : 3 * k + 3])
            for k in range(len(blocks))
        )
        self.assertEqual(len(orders), 6)
        p = 1.0 / 6.0
        se = math.sqrt(p * (1.0 - p) / len(blocks))
        for count in orders.values():
            self.assertLess(abs(count / len(blocks) - p), 5 * se)

    def test_invalid_inputs(self) -> None:
        """Bad labels, replicates and seeds are refused.

        References:
            [EQ-MEAS-DOE-011]. No mathematical equation is evaluated.

        """
        with self.assertRaises(ValueError):
            randomized_complete_block(["A"], ["d1"], 0)
        with self.assertRaises(ValueError):
            randomized_complete_block(["A", "A"], ["d1"], 0)
        with self.assertRaises(ValueError):
            randomized_complete_block(["A", "B"], [], 0)
        with self.assertRaises(ValueError):
            randomized_complete_block(["A", "B"], ["d"], 0, replicates=0)
        with self.assertRaises(ValueError):
            randomized_complete_block(["A", "B"], ["d"], -1)
        with self.assertRaises(TypeError):
            randomized_complete_block(["A", "B"], ["d"], 1.5)  # type: ignore[arg-type]


class RecordTests(unittest.TestCase):
    """Randomization record, digest and audit."""

    def test_digest_matches_independent_computation(self) -> None:
        """The stored digest equals hashlib over the canonical JSON.

        References:
            [EQ-MEAS-DOE-014], [REF-NIST-FIPS-180-4].

        """
        for rec in (
            randomized_complete_block(["A", "B", "C"], ["d1", "d2"], 7).record,
            randomized_latin_square(["µ", "β", "c"], 7).record,
        ):
            self.assertEqual(rec.digest, independent_digest(rec))
            self.assertTrue(rec.verify())
            self.assertEqual(len(rec.digest), 64)

    def test_edit_is_detected_and_audit_reproduces(self) -> None:
        """An edited order fails the digest; a re-hashed edit fails reproduction.

        References:
            [EQ-MEAS-DOE-014].

        """
        plan = randomized_complete_block(["A", "B", "C"], ["d1", "d2"], 21)
        rec = plan.record
        self.assertTrue(audit_randomization(rec))
        swapped = list(rec.order)
        swapped[0], swapped[1] = swapped[1], swapped[0]
        edited = RandomizationRecord(
            rec.method, rec.seed, rec.parameters, tuple(swapped), rec.digest
        )
        self.assertFalse(edited.verify())
        self.assertFalse(audit_randomization(edited))
        rehashed = RandomizationRecord.create(
            rec.method, rec.seed, rec.parameters, swapped
        )
        self.assertTrue(rehashed.verify())
        self.assertFalse(audit_randomization(rehashed))
        wrong_seed = RandomizationRecord.create(
            rec.method, rec.seed + 1, rec.parameters, rec.order
        )
        self.assertFalse(audit_randomization(wrong_seed))

    def test_round_trip_and_reproduction(self) -> None:
        """JSON round trip keeps the digest; reproduction gives an equal record.

        References:
            [EQ-MEAS-DOE-014].

        """
        for rec in (
            randomized_complete_block(["A", "B", "C"], ["d1", "d2"], 8).record,
            randomized_latin_square(4, 8).record,
        ):
            loaded = RandomizationRecord.from_dict(
                json.loads(json.dumps(rec.to_dict()))
            )
            self.assertEqual(loaded, rec)
            self.assertTrue(audit_randomization(loaded))
            self.assertEqual(reproduce_randomization(loaded), rec)

    def test_unknown_method_and_schema_are_refused(self) -> None:
        """A record naming other code is never executed.

        References:
            [EQ-MEAS-DOE-014]. No mathematical equation is evaluated.

        """
        rec = RandomizationRecord.create("os.system", 1, {"cmd": "x"}, [("a",)])
        with self.assertRaises(ValueError):
            reproduce_randomization(rec)
        data = randomized_latin_square(3, 1).record.to_dict()
        data["schema_version"] = 99
        with self.assertRaises(ValueError):
            RandomizationRecord.from_dict(data)
        del data["seed"]
        with self.assertRaises(ValueError):
            RandomizationRecord.from_dict(data)
        with self.assertRaises(ValueError):
            RandomizationRecord("m", 1, {}, (), "xyz")


class ProtocolTests(unittest.TestCase):
    """Experiment protocol and its fingerprint."""

    @staticmethod
    def make(**kwargs: object) -> ExperimentProtocol:
        """Build a protocol with overridable fields.

        Args:
            **kwargs: Field overrides.

        Returns:
            A valid protocol.

        References:
            [EQ-MEAS-DOE-014]. No mathematical equation is evaluated.

        """
        fields: dict[str, object] = {
            "name": "heater trial",
            "factors": (
                ProtocolFactor("temperature", (20.0, 40.0), "degC"),
                ProtocolFactor("day", ("d1", "d2", "d3"), role="block"),
            ),
            "response": "voltage / mV",
            "analysis": "randomized complete block ANOVA",
            "blocking": ("day",),
            "randomization_restriction": "within blocks",
        }
        fields.update(kwargs)
        return ExperimentProtocol(**fields)  # type: ignore[arg-type]

    def test_fingerprint_is_sha256_of_canonical_json(self) -> None:
        """The fingerprint equals hashlib over the sorted-key JSON.

        References:
            [EQ-MEAS-DOE-014], [REF-NIST-FIPS-180-4].

        """
        proto = self.make()
        text = json.dumps(
            proto.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        self.assertEqual(proto.fingerprint(), hashlib.sha256(text.encode()).hexdigest())
        self.assertEqual(proto.fingerprint(), self.make().fingerprint())

    def test_every_field_changes_the_fingerprint(self) -> None:
        """A different level, analysis, restriction or randomization differs.

        References:
            [EQ-MEAS-DOE-014]. No mathematical equation is evaluated.

        """
        base = self.make().fingerprint()
        variants = [
            self.make(analysis="Friedman test"),
            self.make(response="voltage / V"),
            self.make(randomization_restriction="complete"),
            self.make(
                factors=(
                    ProtocolFactor("temperature", (20.0, 45.0), "degC"),
                    ProtocolFactor("day", ("d1", "d2", "d3"), role="block"),
                )
            ),
            self.make(
                randomization=randomized_complete_block(
                    ["20", "40"], ["d1", "d2", "d3"], 3
                ).record
            ),
        ]
        prints = {v.fingerprint() for v in variants}
        self.assertNotIn(base, prints)
        self.assertEqual(len(prints), len(variants))

    def test_amendment_needs_a_reason(self) -> None:
        """Version 2 without a reason is refused; with one it is a new print.

        References:
            [EQ-MEAS-DOE-014]. No mathematical equation is evaluated.

        """
        with self.assertRaises(ValueError):
            self.make(version=2)
        amended = self.make(version=2, amendment_reason="added a third day")
        self.assertNotEqual(amended.fingerprint(), self.make().fingerprint())

    def test_validation(self) -> None:
        """Unknown blocking factors, restrictions and bad levels are refused.

        References:
            [EQ-MEAS-DOE-014]. No mathematical equation is evaluated.

        """
        with self.assertRaises(ValueError):
            self.make(blocking=("shift",))
        with self.assertRaises(ValueError):
            self.make(randomization_restriction="somehow")
        with self.assertRaises(ValueError):
            self.make(blocking=(), randomization_restriction="within blocks")
        with self.assertRaises(ValueError):
            ProtocolFactor("x", (1.0,))
        with self.assertRaises(ValueError):
            ProtocolFactor("x", (1.0, 1.0))
        with self.assertRaises(ValueError):
            ProtocolFactor("x", (1.0, math.nan))
        with self.assertRaises(ValueError):
            ProtocolFactor("x", (1.0, 2.0), role="boss")


if __name__ == "__main__":
    unittest.main()
