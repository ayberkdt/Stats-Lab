"""Tests for interpretation records and reports.

Expected numbers come from fixture FX-13-NOT-EQUIVALENT of the measurement
roadmap (``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``), whose
ID is in the test names; stored values are compared within half a unit of
their last digit, closed forms at relative 1e-12 against the formula
recomputed here. The record rules (exploratory label, causal assumptions,
leakage before "validated") have no stored numbers and are checked as
behaviour.

References:
    [REF-SCHUIRMANN-1987], [REF-NIST-FIPS-180-4].

"""

from __future__ import annotations

import hashlib
import json
import math
import unittest
from typing import Any

from probstat.measurement import (
    InterpretationRecord,
    ScientificObjective,
    check_run_leakage,
    equivalence_from_summary,
    interpretation_from_equivalence,
    interpretation_from_noninferiority,
    interpretation_report,
    noninferiority_test,
)

REL = 1e-12


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


def objective(**overrides: Any) -> ScientificObjective:
    """Return a randomized objective for the FX-13-NOT-EQUIVALENT claim.

    Args:
        overrides: Fields to replace.

    Returns:
        The objective.

    References:
        [EQ-MEAS-INT-009]. No mathematical equation is evaluated.

    """
    fields: dict[str, Any] = {
        "estimand": "mean difference test minus reference",
        "population": "units of the production lot",
        "response": "reading in mV",
        "contrast": "test minus reference",
        "units": "mV",
        "design": "randomized",
        "experimental_unit": "unit",
        "decision_margin": 0.5,
        "hypothesis_family": "equivalence",
        "prospective_plan": "plan-7",
    }
    fields.update(overrides)
    return ScientificObjective(**fields)


COMMON: dict[str, Any] = {
    "protocol_id": "protocol-3",
    "analysis_model": "normal difference with known standard error",
    "assumptions": ["normal sampling distribution of the difference"],
    "valid_scope": "lot A at 20 degC",
    "data_ids": ["run-1", "run-2"],
    "data_hash": "sha256:00",
    "alternatives": ["Welch t interval on the raw readings"],
}


def equivalence_record(**overrides: Any) -> InterpretationRecord:
    """Return the record of FX-13-NOT-EQUIVALENT.

    Args:
        overrides: Objective fields to replace.

    Returns:
        The record.

    References:
        [EQ-MEAS-INT-009]. No mathematical equation is evaluated.

    """
    summary = equivalence_from_summary(0.1, 0.3, 0.5, alpha=0.05)
    return interpretation_from_equivalence(
        "claim-1", objective(**overrides), summary, **COMMON
    )


class NotEquivalentRecordTests(unittest.TestCase):
    """FX-13-NOT-EQUIVALENT carried through the interpretation record."""

    def test_fx_13_not_equivalent_numbers_and_decision(self) -> None:
        """Record holds p 0.7388826804, interval to 0.5934560881, inconclusive."""
        rec = equivalence_record()
        self.assertEqual(rec.decision, "inconclusive")
        assert rec.p_value is not None
        low, high = rec.interval
        assert low is not None and high is not None
        for actual, text in (
            (rec.p_value, "0.7388826804"),
            (low, "-0.3934560881"),
            (high, "0.5934560881"),
        ):
            self.assertLessEqual(abs(actual - float(text)), half_unit(text))
        expected_p = math.erfc((0.1 / 0.3) / math.sqrt(2.0))
        self.assertAlmostEqual(rec.p_value, expected_p, delta=REL)
        self.assertAlmostEqual(rec.level, 0.9, delta=REL)
        self.assertEqual(rec.effect, 0.1)
        self.assertEqual(rec.numbers["upper_margin"], 0.5)

    def test_fx_13_not_equivalent_warns_about_large_p_value(self) -> None:
        """The large p-value is flagged as not evidence of equivalence."""
        rec = equivalence_record()
        joined = " ".join(rec.evidence.warnings)
        self.assertIn("not evidence of equivalence", joined)
        report = interpretation_report(rec)
        self.assertIn("not the probability that a hypothesis is true", report)
        self.assertIn("Failing to reject a difference is not equivalence", report)

    def test_equivalent_and_not_supported_decisions(self) -> None:
        """Equivalent interval is supported; interval wholly outside is not."""
        inside = interpretation_from_equivalence(
            "c", objective(), equivalence_from_summary(0.0, 0.1, 0.5), **COMMON
        )
        self.assertEqual(inside.decision, "supported")
        outside = interpretation_from_equivalence(
            "c", objective(), equivalence_from_summary(2.0, 0.1, 0.5), **COMMON
        )
        self.assertEqual(outside.decision, "not-supported")

    def test_noninferiority_record_for_the_same_numbers(self) -> None:
        """Bound -0.393456 inside -0.5: supported, one-sided interval."""
        result = noninferiority_test(0.1, 0.3, 0.5, alpha=0.05)
        rec = interpretation_from_noninferiority(
            "claim-2", objective(hypothesis_family="noninferiority"), result, **COMMON
        )
        self.assertEqual(rec.decision, "supported")
        self.assertEqual(rec.sides, "lower-bound")
        low, high = rec.interval
        assert low is not None
        self.assertIsNone(high)
        self.assertLessEqual(abs(low - (-0.3934560881)), half_unit("-0.3934560881"))
        self.assertAlmostEqual(rec.level, 0.95, delta=REL)
        self.assertIn("superiority", " ".join(rec.evidence.warnings))
        lower = noninferiority_test(
            0.1, 0.3, 0.5, direction="lower-is-better", alpha=0.05
        )
        rec_lower = interpretation_from_noninferiority(
            "claim-3", objective(), lower, **COMMON
        )
        self.assertEqual(rec_lower.sides, "upper-bound")
        self.assertEqual(rec_lower.decision, "inconclusive")
        self.assertIsNone(rec_lower.interval[0])


class RecordRuleTests(unittest.TestCase):
    """Rules of the record and its serialization."""

    def test_json_roundtrip_and_digest(self) -> None:
        """Canonical JSON rebuilds an equal record; digest is its SHA-256."""
        rec = equivalence_record()
        text = rec.canonical_json()
        again = InterpretationRecord.from_json(text)
        self.assertEqual(again.canonical_json(), text)
        self.assertEqual(again.digest(), rec.digest())
        expected = "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()
        self.assertEqual(rec.digest(), expected)
        self.assertNotIn('": ', text)
        self.assertNotIn(', "', text)
        doc = json.loads(text)
        doc["schema_version"] = 99
        with self.assertRaises(ValueError):
            InterpretationRecord.from_json(json.dumps(doc))
        doc["schema_version"] = 1
        doc["kind"] = "ResultEvidence"
        with self.assertRaises(ValueError):
            InterpretationRecord.from_json(json.dumps(doc))

    def test_digest_changes_with_content(self) -> None:
        """A different data hash gives a different digest."""
        a = equivalence_record()
        summary = equivalence_from_summary(0.1, 0.3, 0.5, alpha=0.05)
        b = interpretation_from_equivalence(
            "claim-1",
            objective(),
            summary,
            **{**COMMON, "data_hash": "sha256:11"},
        )
        self.assertNotEqual(a.digest(), b.digest())

    def test_post_hoc_must_be_exploratory(self) -> None:
        """A post-hoc objective cannot be labelled confirmatory."""
        summary = equivalence_from_summary(0.1, 0.3, 0.5)
        with self.assertRaises(ValueError):
            interpretation_from_equivalence(
                "c", objective(post_hoc=True), summary, **COMMON
            )
        rec = interpretation_from_equivalence(
            "c",
            objective(post_hoc=True),
            summary,
            evidential_status="exploratory",
            **COMMON,
        )
        report = interpretation_report(rec)
        self.assertIn("**EXPLORATORY**", report)
        with self.assertRaises(ValueError):
            interpretation_from_equivalence(
                "c", objective(endpoint_role="exploratory"), summary, **COMMON
            )

    def test_design_requirements(self) -> None:
        """Observational data need causal assumptions; randomized a unit."""
        with self.assertRaises(ValueError):
            objective(design="observational")
        with self.assertRaises(ValueError):
            objective(experimental_unit="")
        obs = objective(
            design="observational",
            causal_assumptions=("no unmeasured confounding of exposure",),
        )
        rec = interpretation_from_equivalence(
            "c", obs, equivalence_from_summary(0.1, 0.3, 0.5), **COMMON
        )
        self.assertIn("Causal assumption: no unmeasured", interpretation_report(rec))

    def test_links_to_protocol_model_and_data_are_required(self) -> None:
        """No data ids, no assumptions or an empty protocol are refused."""
        summary = equivalence_from_summary(0.1, 0.3, 0.5)
        for key, value in (
            ("data_ids", []),
            ("assumptions", []),
            ("protocol_id", " "),
            ("analysis_model", ""),
        ):
            with self.assertRaises(ValueError, msg=key):
                interpretation_from_equivalence(
                    "c", objective(), summary, **{**COMMON, key: value}
                )

    def test_validated_needs_clean_leakage_report(self) -> None:
        """'validated' is refused with leakage, with no report, accepted clean."""
        rec = equivalence_record()
        base = rec.as_dict()
        dirty = check_run_leakage([("a", "r1"), ("b", "r2")], [("c", "r2")])
        clean = check_run_leakage([("a", "r1")], [("b", "r2")])
        self.assertFalse(dirty.clean)
        self.assertTrue(clean.clean)

        def build(label: str, report: Any) -> InterpretationRecord:
            """Return the record with a validation label and leakage report."""
            return InterpretationRecord(
                rec.record_id,
                rec.claim,
                rec.objective,
                rec.protocol_id,
                rec.analysis_model,
                rec.effect,
                rec.interval,
                rec.level,
                rec.decision_rule,
                rec.decision,
                rec.evidence,
                validation_label=label,
                leakage=report,
            )

        with self.assertRaises(ValueError):
            build("validated", None)
        with self.assertRaises(ValueError):
            build("validated", dirty)
        calibrated = build("calibrated", dirty)
        self.assertEqual(calibrated.validation_label, "calibrated")
        good = build("validated", clean)
        again = InterpretationRecord.from_json(good.canonical_json())
        self.assertEqual(again.leakage, clean)
        self.assertEqual(base["validation_label"], "none")

    def test_interval_and_category_checks(self) -> None:
        """Malformed intervals and unknown categories raise ValueError."""
        rec = equivalence_record()

        def build(**kw: Any) -> InterpretationRecord:
            """Return the record with replaced fields."""
            fields: dict[str, Any] = {
                "interval": rec.interval,
                "level": rec.level,
                "decision": rec.decision,
                "sides": rec.sides,
            }
            fields.update(kw)
            return InterpretationRecord(
                rec.record_id,
                rec.claim,
                rec.objective,
                rec.protocol_id,
                rec.analysis_model,
                rec.effect,
                fields["interval"],
                fields["level"],
                rec.decision_rule,
                fields["decision"],
                rec.evidence,
                sides=fields["sides"],
            )

        build()
        for kw in (
            {"interval": (0.5, 0.2)},
            {"interval": (0.2, 0.5)},
            {"interval": (None, 0.5)},
            {"level": 1.0},
            {"decision": "confirmed"},
            {"sides": "both"},
            {"interval": (float("nan"), 0.5)},
        ):
            with self.assertRaises(ValueError, msg=str(kw)):
                build(**kw)

    def test_report_is_generated_from_the_record(self) -> None:
        """The report holds the numbers and never a confirmation phrase."""
        rec = equivalence_record()
        report = interpretation_report(rec)
        self.assertTrue(report.endswith("\n"))
        for needle in (
            "0.7388826804",
            "0.5934560881",
            "-0.3934560881",
            "inconclusive",
            "protocol-3",
            "run-1, run-2",
            "Welch t interval",
            rec.digest(),
            "lot A at 20 degC",
        ):
            self.assertIn(needle, report)
        self.assertNotIn("confirmed", report.lower())
        self.assertNotIn("EXPLORATORY", report)


if __name__ == "__main__":
    unittest.main()
