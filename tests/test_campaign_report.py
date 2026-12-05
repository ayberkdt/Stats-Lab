"""Campaign report, preregistration, integration contracts and release checklist.

Tests of ``uncertis.core.campaign_report`` (ADR-0450) and of the
documents under ``docs/research/math-infrastructure-release/``:

- the four stored results of the integrated cases B1 to B4 convert to valid
  reports, every stored number is carried unchanged, and the digest of the
  source is recomputed here with ``hashlib``;
- a report whose preregistration digest is missing, unsupplied, changed or
  written after the run started is refused;
- every API named in the integration contract resolves, the example of the
  contract runs and gives the hand-derived gradient, and each behaviour the
  contract lists as relied on is checked;
- the release checklist and the handoff template are checked line by line
  against the files and commands they name, with a temporary copy for the
  negative case.

Expected values come from hand derivations (stated in the tests), exact
``Fraction`` arithmetic or ``hashlib``, never from the module under test.

References:
    Requirement rows MR-13-01, MR-13-04, MR-13-05, MR-12-09 of
    ``docs/research/math-infrastructure-progress.md``.

"""

from __future__ import annotations

import hashlib
import importlib
import json
import re
import shlex
import shutil
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from typing import Any

from uncertis.core import (
    CAMPAIGN_REPORT_REQUIRED_SECTIONS,
    CampaignReport,
    CampaignReportError,
    Preregistration,
    PreregistrationError,
    ResultEvidence,
    campaign_report_from_stored,
    canonical_json,
    check_preregistration,
    load_stored_campaign_report,
    validate_campaign_report,
)
from uncertis.core import solver_status as status_module
from uncertis.core.stability import MODULE_STABILITY

RUN_STARTED = "2026-12-05T09:00:00+00:00"
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
RELEASE_DOCS = ROOT / "docs" / "research" / "math-infrastructure-release"
CASES = {
    "B1-inverse-diffusion": "case_b1_inverse_diffusion.json",
    "B2-elastic-bar": "case_b2_elastic_bar.json",
    "B3": "case_b3_dynamic_calibration.json",
    "B4-budgeted-design": "case_b4_budgeted_design.json",
}


def _stored(name: str) -> dict[str, Any]:
    """Return a stored result parsed by the standard library.

    Args:
        name: File name under ``benchmarks/results``.

    Returns:
        The parsed document.

    References:
        No mathematical equation is evaluated.

    """
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def _independent_digest(value: object) -> str:
    """Return the SHA-256 digest of the canonical text, written with hashlib.

    Args:
        value: Plain finite data.

    Returns:
        ``"sha256:<hex>"``.

    References:
        No mathematical equation is evaluated.

    """
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _prereg(**changes: Any) -> Preregistration:
    """Return a preregistration of a coverage target, with fields replaced.

    Args:
        **changes: Fields to override.

    Returns:
        The record.

    References:
        No mathematical equation is evaluated.

    """
    fields: dict[str, Any] = {
        "prereg_id": "PR-001",
        "hypothesis": "the nominal 95% interval covers the truth in 93% of runs",
        "estimator": "empirical coverage of the interval over independent replications",
        "sample_size_rule": "500 replications: binomial half-width at most 0.02 at 95%",
        "stopping_rule": "fixed sample; no optional stopping",
        "decision_rule": "pass when the lower Clopper-Pearson bound is at least 0.93",
        "registered_at": "2026-12-05T08:00:00+00:00",
        "parameters": {"replications": 500, "level": 0.95, "seeds": [11, 12, 13]},
    }
    fields.update(changes)
    return Preregistration(**fields)


def _minimal_report(**changes: Any) -> CampaignReport:
    """Return a small valid report, with fields replaced.

    Args:
        **changes: Fields to override.

    Returns:
        The report.

    References:
        No mathematical equation is evaluated.

    """
    fields: dict[str, Any] = {
        "case_id": "T-1",
        "title": "toy",
        "command": "python toy.py",
        "seed_lineage": {"root_seed": 7},
        "assumptions": ["noise is Gaussian"],
        "objective_history": [3.0, 2.0, 1.0],
    }
    fields.update(changes)
    return CampaignReport(**fields)


class StoredCaseTests(unittest.TestCase):
    """The stored results of B1 to B4 convert to valid campaign reports."""

    def test_each_stored_result_converts_and_validates(self) -> None:
        """Fixture: B1 to B4 give reports that pass the schema and round trip."""
        for case_id, name in CASES.items():
            with self.subTest(case=case_id):
                report = load_stored_campaign_report(RESULTS / name)
                self.assertEqual(report.case_id, case_id)
                text = report.canonical_json()
                self.assertEqual(validate_campaign_report(json.loads(text)), ())
                again = CampaignReport.from_json(text)
                self.assertEqual(again.canonical_json(), text)
                self.assertEqual(again.digest(), report.digest())
                self.assertFalse(report.claims_statistical_target)

    def test_every_stored_key_is_accounted_for_type_exactly(self) -> None:
        """Key sets agree and each stored value is unchanged, compared as text.

        A stored key is read by the adapter, routed to ``provenance`` or kept
        in ``extra``; none is dropped. Values are compared by their canonical
        text (so ``1`` and ``1.0`` differ) except the sections the adapter
        reports as wrapped, which are compared after unwrapping.
        """
        renames = {"kkt_or_residual_evidence": "residual_evidence"}
        for case_id, name in CASES.items():
            with self.subTest(case=case_id):
                stored = _stored(name)
                report = load_stored_campaign_report(RESULTS / name)
                doc = report.as_dict()
                wrapped = report.source["wrapped_sections"]
                accounted = set(doc["extra"])
                for key, value in stored.items():
                    if key == "environment":
                        self.assertEqual(
                            json.dumps(
                                doc["provenance"]["environment"], sort_keys=True
                            ),
                            json.dumps(value, sort_keys=True),
                        )
                        accounted.add(key)
                        continue
                    if key in ("case", "profile", "schema_version"):
                        accounted.add(key)
                        continue
                    if key == "title" and "title" in stored:
                        self.assertEqual(doc["title"], value)
                        accounted.add(key)
                        continue
                    target = renames.get(key, key)
                    if target in doc:
                        got = doc[target]
                        if target in wrapped:
                            got = got[
                                "description" if wrapped[target] == "text" else "items"
                            ]
                        self.assertEqual(
                            json.dumps(got, sort_keys=True),
                            json.dumps(value, sort_keys=True),
                            target,
                        )
                        accounted.add(key)
                    else:
                        self.assertIn(key, doc["extra"])
                        self.assertEqual(
                            json.dumps(doc["extra"][key], sort_keys=True),
                            json.dumps(value, sort_keys=True),
                        )
                self.assertEqual(accounted, set(stored))

    def test_b4_environment_is_kept_in_provenance(self) -> None:
        """B4 stores its interpreter and platform as ``environment``: not dropped."""
        stored = _stored("case_b4_budgeted_design.json")
        report = load_stored_campaign_report(RESULTS / CASES["B4-budgeted-design"])
        self.assertEqual(report.provenance["environment"], stored["environment"])
        self.assertEqual(report.extra, {})

    def test_unknown_stored_key_goes_to_extra(self) -> None:
        """A key outside the schema is carried verbatim, never discarded."""
        stored = _stored("case_b4_budgeted_design.json")
        stored["novel_field"] = {"a": [1, 2.0]}
        report = campaign_report_from_stored(stored, source_label="x.json")
        self.assertEqual(report.extra, {"novel_field": {"a": [1, 2.0]}})

    def test_environment_conflict_is_refused(self) -> None:
        """The stored environment and a caller's environment cannot both win."""
        stored = _stored("case_b4_budgeted_design.json")
        with self.assertRaises(CampaignReportError):
            campaign_report_from_stored(
                stored, source_label="x.json", provenance={"environment": {}}
            )
        report = campaign_report_from_stored(
            stored, source_label="x.json", provenance={"commit": "abc"}
        )
        self.assertEqual(report.provenance["commit"], "abc")

    def test_source_digest_is_recomputed_independently(self) -> None:
        """The recorded source digest equals a hashlib digest of the stored data."""
        for case_id, name in CASES.items():
            with self.subTest(case=case_id):
                report = load_stored_campaign_report(RESULTS / name)
                self.assertEqual(
                    report.source["digest"], _independent_digest(_stored(name))
                )
                self.assertEqual(report.source["label"], name)

    def test_shape_differences_are_wrapped_and_recorded(self) -> None:
        """Text or lists stored for a mapping are wrapped; the report says which."""
        text_sections = {
            "derivative_provider",
            "backend",
            "linear_solver_settings",
            "model_and_mesh_version",
            "failure_handling",
            "validation_plan",
        }
        b4 = _stored("case_b4_budgeted_design.json")
        report = load_stored_campaign_report(RESULTS / CASES["B4-budgeted-design"])
        self.assertEqual(
            report.source["wrapped_sections"], {n: "text" for n in text_sections}
        )
        for name in text_sections:
            self.assertEqual(getattr(report, name), {"description": b4[name]})
        b3 = _stored("case_b3_dynamic_calibration.json")
        report = load_stored_campaign_report(RESULTS / CASES["B3"])
        self.assertEqual(
            report.source["wrapped_sections"],
            {
                "backend": "text",
                "linear_solver_settings": "text",
                "failure_handling": "text",
                "validation_plan": "list",
            },
        )
        self.assertEqual(report.validation_plan, {"items": b3["validation_plan"]})
        # The schema version is kept as stored text, not normalized.
        self.assertEqual(report.source["schema_version"], "1.0")
        for case_id in ("B1-inverse-diffusion", "B2-elastic-bar"):
            other = load_stored_campaign_report(RESULTS / CASES[case_id])
            self.assertEqual(other.source["wrapped_sections"], {})
            self.assertEqual(other.source["schema_version"], "1")

    def test_missing_section_in_a_stored_document_is_refused(self) -> None:
        """A stored document without a section is not given a made-up one."""
        stored = _stored("case_b4_budgeted_design.json")
        del stored["seed_lineage"]
        with self.assertRaises(CampaignReportError) as raised:
            campaign_report_from_stored(stored, source_label="x.json")
        self.assertIn("seed_lineage", str(raised.exception))

    def test_markdown_names_the_digests_and_the_command(self) -> None:
        """The human-readable form carries the reproduce command and digests."""
        report = load_stored_campaign_report(RESULTS / CASES["B2-elastic-bar"])
        text = report.to_markdown()
        self.assertIn(report.digest(), text)
        self.assertIn(report.source["digest"], text)
        self.assertIn("python benchmarks/case_b2_elastic_bar.py", text)
        self.assertIn("## Unresolved findings", text)
        for finding in _stored(CASES["B2-elastic-bar"])["unresolved_findings"]:
            self.assertIn(finding, text)


class SchemaTests(unittest.TestCase):
    """The schema check and the record constructor refuse malformed reports."""

    def setUp(self) -> None:
        """Build a valid document."""
        self.doc = json.loads(_minimal_report().canonical_json())

    def test_valid_document_has_no_problem(self) -> None:
        """A minimal report validates and carries every required section."""
        self.assertEqual(validate_campaign_report(self.doc), ())
        for name in CAMPAIGN_REPORT_REQUIRED_SECTIONS:
            self.assertIn(name, self.doc)

    def test_each_problem_is_listed(self) -> None:
        """Missing section, wrong shape, wrong version and bad digest are named."""
        del self.doc["budgets"]
        self.doc["units"] = ["not", "a", "mapping"]
        self.doc["schema_version"] = 99
        self.doc["preregistration_digest"] = "sha256:abc"
        self.doc["assumptions"] = "text"
        problems = " | ".join(validate_campaign_report(self.doc))
        for fragment in (
            "section budgets is missing",
            "section units must be a mapping",
            "schema_version must be 1",
            "preregistration_digest is not a sha256 digest",
            "section assumptions must be a list",
        ):
            self.assertIn(fragment, problems)

    def test_non_object_and_wrong_kind(self) -> None:
        """A list and a foreign kind are refused."""
        self.assertEqual(
            validate_campaign_report([1]), ("the report is not an object",)
        )
        self.doc["kind"] = "ResultEvidence"
        self.assertIn("kind must be", " ".join(validate_campaign_report(self.doc)))

    def test_nonfinite_number_is_refused(self) -> None:
        """NaN and infinity never enter a report."""
        with self.assertRaises(CampaignReportError):
            _minimal_report(budgets={"x": float("nan")})
        with self.assertRaises(CampaignReportError):
            _minimal_report(objective_history=[1.0, float("inf")])
        self.doc["budgets"] = {"x": float("nan")}
        self.assertTrue(validate_campaign_report(self.doc))

    def test_constructor_refuses_empty_identifiers_and_wrong_shapes(self) -> None:
        """Empty command, text where a mapping is wanted, empty seed lineage."""
        with self.assertRaises(CampaignReportError):
            _minimal_report(command="  ")
        with self.assertRaises(CampaignReportError):
            _minimal_report(units="m")
        with self.assertRaises(CampaignReportError):
            _minimal_report(assumptions="one text")
        self.doc["seed_lineage"] = {}
        self.assertIn("seed_lineage is empty", validate_campaign_report(self.doc))

    def test_default_report_is_refused_not_half_built(self) -> None:
        """A report with no seed lineage cannot be built (constructor = validator)."""
        with self.assertRaises(CampaignReportError):
            CampaignReport("X", "t", "python x.py")
        doc = json.loads(_minimal_report().canonical_json())
        doc["seed_lineage"] = {}
        self.assertIn("seed_lineage is empty", validate_campaign_report(doc))
        with self.assertRaises(CampaignReportError):
            CampaignReport.from_json(json.dumps(doc))

    def test_validator_and_constructor_agree(self) -> None:
        """Whatever the constructor refuses the validator lists, and conversely."""
        digest = "sha256:" + "0" * 64
        bad_changes: dict[str, Any] = {
            "run_started_at": "not a time",
            "source": [1],
            "profile": 3,
            "claims_statistical_target": "no",
            "unexpected": 1,
            "preregistration_digest": digest,
            "kind": "Other",
            "seed_lineage": {},
        }
        for key, value in bad_changes.items():
            with self.subTest(key=key):
                doc = json.loads(_minimal_report().canonical_json())
                doc[key] = value
                problems = validate_campaign_report(doc)
                self.assertTrue(problems, key)
                with self.assertRaises(CampaignReportError):
                    CampaignReport.from_json(json.dumps(doc))
        good = json.loads(_minimal_report().canonical_json())
        self.assertEqual(validate_campaign_report(good), ())
        self.assertEqual(
            CampaignReport.from_json(json.dumps(good)).canonical_json(),
            json.dumps(good, sort_keys=True, separators=(",", ":")),
        )

    def test_unknown_key_is_listed_not_dropped(self) -> None:
        """An extra key is a problem, and from_json refuses instead of dropping it."""
        doc = json.loads(_minimal_report().canonical_json())
        doc["provenance_manifest"] = {"x": 1}
        self.assertIn(
            "unknown keys: provenance_manifest", validate_campaign_report(doc)
        )

    def test_boolean_flag_must_be_boolean(self) -> None:
        """A text flag is named as a type problem."""
        doc = json.loads(_minimal_report().canonical_json())
        doc["claims_statistical_target"] = "no"
        self.assertIn(
            "claims_statistical_target must be a boolean",
            validate_campaign_report(doc),
        )

    def test_from_json_refuses_a_foreign_version(self) -> None:
        """A report of another schema version is not rebuilt."""
        self.doc["schema_version"] = 2
        with self.assertRaises(CampaignReportError):
            CampaignReport.from_json(json.dumps(self.doc))

    def test_report_and_evidence_share_one_canonical_form(self) -> None:
        """The digest of a report is the hashlib digest of its canonical text."""
        report = _minimal_report()
        self.assertEqual(report.digest(), _independent_digest(report.as_dict()))
        self.assertEqual(report.canonical_json(), canonical_json(report.as_dict()))

    def test_digest_changes_with_any_field(self) -> None:
        """One changed number changes the digest."""
        base = _minimal_report()
        other = _minimal_report(budgets={"n": 1})
        self.assertNotEqual(base.digest(), other.digest())


class PreregistrationTests(unittest.TestCase):
    """A report is refused when its preregistration cannot be relied on."""

    def test_digest_is_the_hash_of_the_canonical_record(self) -> None:
        """Known answer: the document is written out literally and hashed."""
        record = Preregistration(
            "Q-7",
            "the error rate is below 5%",
            "empirical error rate",
            "1200 runs",
            "fixed sample",
            "pass if the upper bound is below 0.05",
            "2026-12-05T08:00:00-05:00",
            {"n": 1200, "level": 0.95, "seeds": [1, 2]},
        )
        by_hand = {
            "kind": "Preregistration",
            "schema_version": 1,
            "prereg_id": "Q-7",
            "hypothesis": "the error rate is below 5%",
            "estimator": "empirical error rate",
            "sample_size_rule": "1200 runs",
            "stopping_rule": "fixed sample",
            "decision_rule": "pass if the upper bound is below 0.05",
            "registered_at": "2026-12-05T08:00:00-05:00",
            "parameters": {"n": 1200, "level": 0.95, "seeds": [1, 2]},
        }
        self.assertEqual(record.digest(), _independent_digest(by_hand))
        self.assertEqual(Preregistration.from_json(record.canonical_json()), record)

    def test_text_is_stored_as_written(self) -> None:
        """A whitespace change changes the digest (no stripping before hashing)."""
        self.assertNotEqual(
            _prereg(hypothesis=" h ").digest(), _prereg(hypothesis="h").digest()
        )
        with self.assertRaises(CampaignReportError):
            _prereg(hypothesis="   ")

    def test_seed_set_and_level_are_required(self) -> None:
        """Document 12 section 7: the seed set and the level are fixed in advance."""
        good = {"seeds": [1], "level": 0.95}
        for bad in (
            {},
            {"level": 0.95},
            {"seeds": [1]},
            {"seeds": [], "level": 0.95},
            {"seeds": ["a"], "level": 0.95},
            {"seeds": [1], "level": 1.5},
            {"seeds": [1], "level": True},
        ):
            with self.subTest(bad=bad), self.assertRaises(CampaignReportError):
                _prereg(parameters=bad)
        self.assertEqual(_prereg(parameters=good).parameters, good)

    def test_target_without_run_start_is_refused(self) -> None:
        """The time order is never skipped: no run_started_at, no preregistration."""
        record = _prereg(registered_at="2030-01-01T00:00:00+00:00")
        stored = load_stored_campaign_report(RESULTS / CASES["B4-budgeted-design"])
        self.assertEqual(stored.run_started_at, "")
        with self.assertRaises(PreregistrationError):
            stored.with_preregistration(record)
        with self.assertRaises(PreregistrationError):
            _minimal_report(preregistration_digest=record.digest())
        # With the run start given, the 2030 record is refused as late.
        cited = stored.with_preregistration(
            record, run_started_at="2026-12-05T09:00:00+00:00"
        )
        with self.assertRaises(PreregistrationError) as raised:
            check_preregistration(cited, record)
        self.assertIn("after the run started", str(raised.exception))
        # A report altered into the no-run-start state is refused by the checker.
        ok = _prereg()
        built = _minimal_report(run_started_at=RUN_STARTED).with_preregistration(ok)
        object.__setattr__(built, "run_started_at", "")
        with self.assertRaises(PreregistrationError) as raised:
            check_preregistration(built, ok)
        self.assertIn("no run_started_at", str(raised.exception))

    def test_check_reports_that_the_order_was_checked(self) -> None:
        """An accepted citation says time_order_checked; no citation says not."""
        record = _prereg()
        cited = _minimal_report(run_started_at=RUN_STARTED).with_preregistration(record)
        self.assertTrue(check_preregistration(cited, record).time_order_checked)
        self.assertFalse(
            check_preregistration(_minimal_report(), None).time_order_checked
        )

    def test_matching_record_is_accepted(self) -> None:
        """Fixture: an intact record, registered before the run, passes."""
        record = _prereg()
        report = _minimal_report(run_started_at="2026-12-05T09:00:00+00:00")
        report = report.with_preregistration(record)
        outcome = check_preregistration(report, record)
        self.assertTrue(outcome.required)
        self.assertEqual(outcome.digest, record.digest())

    def test_changed_hypothesis_is_refused(self) -> None:
        """Fixture: a report with a changed preregistration is refused."""
        record = _prereg()
        report = _minimal_report(run_started_at=RUN_STARTED).with_preregistration(
            record
        )
        changed = _prereg(hypothesis="the nominal 95% interval covers in at least 90%")
        with self.assertRaises(PreregistrationError) as raised:
            check_preregistration(report, changed)
        self.assertIn("changed", str(raised.exception))

    def test_changed_number_inside_parameters_is_refused(self) -> None:
        """A different replication count changes the digest and is refused."""
        record = _prereg()
        report = _minimal_report(run_started_at=RUN_STARTED).with_preregistration(
            record
        )
        changed = _prereg(
            parameters={"replications": 50, "level": 0.95, "seeds": [11, 12, 13]}
        )
        self.assertNotEqual(changed.digest(), record.digest())
        with self.assertRaises(PreregistrationError):
            check_preregistration(report, changed)

    def test_missing_digest_is_refused(self) -> None:
        """A report that claims a target and cites no digest cannot be built."""
        with self.assertRaises(PreregistrationError):
            _minimal_report(claims_statistical_target=True)
        doc = json.loads(_minimal_report().canonical_json())
        doc["claims_statistical_target"] = True
        self.assertIn(
            "a statistical target needs a preregistration digest",
            validate_campaign_report(doc),
        )

    def test_digest_removed_after_construction_is_refused(self) -> None:
        """A digest stripped from a built report is still caught by the checker."""
        record = _prereg()
        report = _minimal_report(run_started_at=RUN_STARTED).with_preregistration(
            record
        )
        object.__setattr__(report, "preregistration_digest", "")
        with self.assertRaises(PreregistrationError) as raised:
            check_preregistration(report, record)
        self.assertIn("cites no digest", str(raised.exception))

    def test_record_not_supplied_is_refused(self) -> None:
        """A cited digest without the record cannot be verified."""
        report = _minimal_report(run_started_at=RUN_STARTED).with_preregistration(
            _prereg()
        )
        with self.assertRaises(PreregistrationError):
            check_preregistration(report, None)

    def test_uncited_record_is_refused(self) -> None:
        """A record offered to a report that does not cite one is not ignored."""
        with self.assertRaises(PreregistrationError):
            check_preregistration(_minimal_report(), _prereg())

    def test_report_without_target_needs_nothing(self) -> None:
        """A deterministic study with no statistical target passes with no record."""
        outcome = check_preregistration(_minimal_report(), None)
        self.assertFalse(outcome.required)
        self.assertEqual(outcome.digest, "")

    def test_record_written_after_the_run_started_is_refused(self) -> None:
        """Time order: the record must be registered no later than the run start."""
        record = _prereg(registered_at="2026-12-05T10:00:00+00:00")
        report = _minimal_report(
            run_started_at="2026-12-05T09:00:00+00:00"
        ).with_preregistration(record)
        with self.assertRaises(PreregistrationError) as raised:
            check_preregistration(report, record)
        self.assertIn("after the run started", str(raised.exception))
        # The same instant in another offset is not after: 11:00+02:00 is 09:00Z.
        ok = _prereg(registered_at="2026-12-05T11:00:00+02:00")
        fine = _minimal_report(
            run_started_at="2026-12-05T09:00:00+00:00"
        ).with_preregistration(ok)
        self.assertTrue(check_preregistration(fine, ok).required)

    def test_time_stamp_without_offset_is_refused(self) -> None:
        """A naive time cannot be ordered and is not accepted."""
        with self.assertRaises(CampaignReportError):
            _prereg(registered_at="2026-12-05T08:00:00")
        with self.assertRaises(CampaignReportError):
            _minimal_report(run_started_at="2026-12-05 09:00")

    def test_empty_rule_is_refused(self) -> None:
        """Every rule of the record must be written."""
        for name in (
            "hypothesis",
            "estimator",
            "sample_size_rule",
            "stopping_rule",
            "decision_rule",
        ):
            with self.subTest(field=name), self.assertRaises(CampaignReportError):
                _prereg(**{name: ""})

    def test_stored_case_reports_can_cite_a_preregistration(self) -> None:
        """A stored study report gains the digest and is then checked."""
        record = _prereg()
        report = load_stored_campaign_report(RESULTS / CASES["B4-budgeted-design"])
        cited = report.with_preregistration(record, run_started_at=RUN_STARTED)
        self.assertTrue(check_preregistration(cited, record).required)
        self.assertEqual(
            validate_campaign_report(json.loads(cited.canonical_json())), ()
        )


# ---------------------------------------------------------------------------
# Integration contracts


def _contract_text() -> str:
    """Return the text of the integration contract document.

    References:
        No mathematical equation is evaluated.

    """
    return (RELEASE_DOCS / "integration-contracts.md").read_text(encoding="utf-8")


API_NAME = re.compile(r"`(uncertis(?:\.[A-Za-z_][A-Za-z0-9_]*)+)`")


def resolve_api(name: str) -> object:
    """Resolve a dotted name, preferring an attribute of the package.

    The longest importable package prefix short of the whole name is tried
    first and the remaining parts are looked up as attributes (so
    ``uncertis.numerics.linalg.minres`` is the function that the package exports, not
    the submodule of the same name); only when that fails is the whole name
    imported as a module.

    Args:
        name: For example ``"uncertis.numerics.linalg.LinearOperator"``.

    Returns:
        The object.

    Raises:
        LookupError: If a part does not resolve.

    References:
        No mathematical equation is evaluated.

    """
    parts = name.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        try:
            obj: object = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        try:
            for attribute in parts[cut:]:
                obj = getattr(obj, attribute)
        except AttributeError:
            continue
        return obj
    try:
        return importlib.import_module(name)
    except ImportError as error:
        raise LookupError(f"{name}: cannot resolve") from error


def unresolved_names(text: str) -> list[str]:
    """Return the dotted API names in ``text`` that do not resolve.

    Args:
        text: A document.

    Returns:
        The names, sorted.

    References:
        No mathematical equation is evaluated.

    """
    bad = []
    for name in sorted(set(API_NAME.findall(text))):
        try:
            resolve_api(name)
        except LookupError:
            bad.append(name)
    return bad


class ContractDocumentTests(unittest.TestCase):
    """Every API the integration contract names exists."""

    def test_every_named_api_resolves(self) -> None:
        """Fixture: all dotted names in the contract resolve."""
        text = _contract_text()
        names = set(API_NAME.findall(text))
        self.assertGreaterEqual(len(names), 20)
        self.assertEqual(unresolved_names(text), [])

    def test_a_missing_name_is_caught(self) -> None:
        """Negative control: a made-up name is reported unresolved."""
        text = _contract_text() + "\nAlso `uncertis.numerics.linalg.NoSuchOperator`.\n"
        self.assertEqual(
            unresolved_names(text), ["uncertis.numerics.linalg.NoSuchOperator"]
        )
        text = _contract_text() + "\nAlso `uncertis.nosuchpackage.Thing`.\n"
        self.assertEqual(unresolved_names(text), ["uncertis.nosuchpackage.Thing"])

    def test_named_contract_tests_exist(self) -> None:
        """Every 'Contract test: X' in the document is a class of this module."""
        wanted = set(re.findall(r"Contract test:\s+`(\w+)`", _contract_text()))
        self.assertGreaterEqual(len(wanted), 6)
        for name in wanted:
            self.assertTrue(
                isinstance(globals().get(name), type), f"missing test class {name}"
            )

    def test_new_module_is_registered_experimental(self) -> None:
        """The report module carries the experimental label."""
        self.assertEqual(
            MODULE_STABILITY["core.campaign_report"], "experimental"
        )

    def test_stability_labels_in_the_document_match_the_registry(self) -> None:
        """Every label of the table is the registry label of the defining module."""
        from uncertis.core.stability import package_stability

        rows = re.findall(
            r"(?m)^\| `(uncertis[\w.]+)` \| (stable|provisional|experimental) \|$",
            _contract_text(),
        )
        self.assertGreaterEqual(len(rows), 15)
        listed = {name for name, _ in rows}
        for name, label in rows:
            obj = resolve_api(name)
            module = getattr(obj, "__module__", None)
            self.assertIsInstance(module, str, name)
            self.assertEqual(package_stability(str(module)), label, name)
        # Every API named in section 3 (items 1 to 7) appears in the table.
        body = _contract_text().split("## 3. Relied on")[1].split("### 3.1")[0]
        for name in set(API_NAME.findall(body)):
            if name.count(".") >= 2 and not isinstance(resolve_api(name), type(re)):
                obj = resolve_api(name)
                if isinstance(obj, (frozenset, tuple)) or "." in getattr(
                    obj, "__qualname__", ""
                ):
                    continue  # a constant or a method of a listed class
                self.assertIn(name, listed, name)

    def test_example_runs_and_matches_the_hand_gradient(self) -> None:
        """The example is executed: A u = B m, Q = |u|^2/2, m = (1, 1/2).

        By hand: B m = (1, 1), u = A^-1 B m = (1/5)[[3,-1],[-1,2]] (1,1) =
        (2/5, 1/5); J = (4/25 + 1/25)/2 = 1/10; p = A^-T u = (1/5, 0);
        grad = B' p = (1/5, 0).
        """
        blocks = re.findall(
            r"```python contract-example\n(.*?)```", _contract_text(), flags=re.S
        )
        self.assertEqual(len(blocks), 1)
        scope: dict[str, Any] = {}
        exec(compile(blocks[0], "contract-example", "exec"), scope)  # noqa: S102
        self.assertEqual(scope["status"], "converged")
        self.assertAlmostEqual(scope["gradient"][0], 0.2, places=12)
        self.assertAlmostEqual(scope["gradient"][1], 0.0, places=12)
        self.assertAlmostEqual(scope["result"].value, 0.1, places=12)
        self.assertEqual(
            [Fraction(2, 5), Fraction(1, 5)],
            [Fraction(x).limit_denominator(1000) for x in scope["result"].state],
        )


class OperatorContractTests(unittest.TestCase):
    """Any object with shape, matvec and rmatvec is an operator (section 3, 1-2)."""

    class Plain:
        """A user operator ``[[4, 1], [1, 3]]`` that knows nothing of the library."""

        shape = (2, 2)

        def matvec(self, x: Any) -> tuple[float, float]:
            """Return ``A x``."""
            return (4.0 * x[0] + x[1], x[0] + 3.0 * x[1])

        def rmatvec(self, y: Any) -> tuple[float, float]:
            """Return ``A' y`` (A is symmetric)."""
            return (4.0 * y[0] + y[1], y[0] + 3.0 * y[1])

    class WrongTranspose(Plain):
        """The same operator with a wrong transpose."""

        def rmatvec(self, y: Any) -> tuple[float, float]:
            """Return a vector that is not ``A' y``."""
            return (4.0 * y[0], 3.0 * y[1] + 0.5 * y[0])

    def test_structural_protocol_and_adjoint_test(self) -> None:
        """The class is an operator; the dot test passes and flags a bad transpose."""
        from uncertis.numerics.linalg import LinearOperator, adjoint_test

        self.assertIsInstance(self.Plain(), LinearOperator)
        good = adjoint_test(self.Plain(), (1.0, -2.0), (0.5, 3.0))
        bad = adjoint_test(self.WrongTranspose(), (1.0, -2.0), (0.5, 3.0))
        self.assertTrue(good.passed)
        self.assertFalse(bad.passed)

    def test_krylov_solver_accepts_it(self) -> None:
        """MINRES on the user operator gives x = (1/11, 7/11) for b = (1, 2)."""
        from uncertis.numerics.linalg import minres

        result = minres(self.Plain(), (1.0, 2.0), tolerance=1e-12)
        self.assertTrue(result.converged)
        exact = (Fraction(1, 11), Fraction(7, 11))
        for got, want in zip(result.solution, exact, strict=True):
            self.assertAlmostEqual(got, float(want), places=10)

    def test_gmres_accepts_it_too(self) -> None:
        """GMRES on the same operator gives x = (1/11, 7/11)."""
        from uncertis.numerics.linalg import gmres

        result = gmres(self.Plain(), (1.0, 2.0), tolerance=1e-12)
        self.assertTrue(result.converged)
        for got, want in zip(result.solution, (1 / 11, 7 / 11), strict=True):
            self.assertAlmostEqual(got, want, places=10)

    def test_counting_wrapper_counts_each_direction(self) -> None:
        """Forward and transpose applications are counted separately."""
        from uncertis.numerics.linalg import CountingOperator

        counted = CountingOperator(self.Plain())
        counted.matvec((1.0, 0.0))
        counted.matvec((0.0, 1.0))
        counted.rmatvec((1.0, 1.0))
        counts = counted.counts
        self.assertEqual((counts.forward, counts.transpose), (2, 1))


class ImplicitDerivativeContractTests(unittest.TestCase):
    """The implicit tangent of a user residual (section 3, 3)."""

    @staticmethod
    def _residual(u: Any, theta: Any) -> tuple[Any]:
        """Return ``F = u^2 - theta`` (root ``u = sqrt(theta)``)."""
        return (u[0] * u[0] - theta[0],)

    def test_tangent_at_a_converged_root(self) -> None:
        """With theta = 4, u = 2: du/dtheta = 1/(2u) = 1/4, so d = 1 gives 1/4."""
        from uncertis.numerics import residual_implicit_tangent

        out = residual_implicit_tangent(
            self._residual,
            (4.0,),
            (1.0,),
            u=(2.0,),
            jacobian_u=lambda u, th: ((2.0 * u[0],),),
            jacobian_theta=lambda u, th: ((-1.0,),),
        )
        self.assertAlmostEqual(out.tangent[0], 0.25, places=12)
        self.assertTrue(out.certificate.certified)

    def test_a_point_that_is_not_a_root_is_refused_or_uncertified(self) -> None:
        """The point u = 2.1 fails the primal test: it raises or is uncertified."""
        from uncertis.numerics import PrimalNotConvergedError, residual_implicit_tangent

        kwargs: dict[str, Any] = {
            "u": (2.1,),
            "jacobian_u": lambda u, th: ((2.0 * u[0],),),
            "jacobian_theta": lambda u, th: ((-1.0,),),
        }
        with self.assertRaises(PrimalNotConvergedError):
            residual_implicit_tangent(self._residual, (4.0,), (1.0,), **kwargs)
        out = residual_implicit_tangent(
            self._residual, (4.0,), (1.0,), allow_uncertified=True, **kwargs
        )
        self.assertFalse(out.certificate.certified)


class ReducedFunctionalContractTests(unittest.TestCase):
    """The adjoint gradient from an external solver (section 3, 4)."""

    def _example(self) -> dict[str, Any]:
        """Run the contract example and return its scope."""
        block = re.findall(
            r"```python contract-example\n(.*?)```", _contract_text(), flags=re.S
        )[0]
        scope: dict[str, Any] = {}
        exec(compile(block, "contract-example", "exec"), scope)  # noqa: S102
        return scope

    def test_gradient_matches_a_central_difference_of_the_value(self) -> None:
        """Independent check: central difference of J agrees with the adjoint."""
        from uncertis.inverse import ReducedFunctional

        scope = self._example()
        functional = ReducedFunctional(scope["model"], scope["goal"])
        m = (1.0, 0.5)
        grad = functional.gradient(m).gradient
        h = 1e-6
        for k in range(2):
            up = list(m)
            dn = list(m)
            up[k] += h
            dn[k] -= h
            fd = (functional.value(tuple(up)) - functional.value(tuple(dn))) / (2 * h)
            self.assertAlmostEqual(grad[k], fd, places=7)

    def test_a_wrong_transpose_solve_is_not_reported_converged(self) -> None:
        """The adjoint residual uses state_product, so a bad solve is caught."""
        from dataclasses import replace

        from uncertis.inverse import ReducedFunctional

        scope = self._example()
        model = scope["model"]
        good = model.state_solve

        def bad(u: Any, m: Any, rhs: Any, transpose: bool) -> Any:
            """Return a solve whose transpose branch is 10 percent off."""
            x = good(u, m, rhs, transpose)
            return tuple(1.1 * v for v in x) if transpose else x

        broken = replace(model, state_solve=bad)
        result = ReducedFunctional(broken, scope["goal"]).gradient((1.0, 0.5))
        self.assertNotEqual(result.status, "converged")
        self.assertFalse(result.converged)


class ProviderContractTests(unittest.TestCase):
    """Derivative-product declarations (section 3, 5)."""

    def test_undeclared_capability_is_refused(self) -> None:
        """A provider with value and gradient refuses jvp and hvp."""
        from uncertis.numerics import CapabilityError, ProductProvider

        provider = ProductProvider(
            2,
            1,
            value=lambda x: x[0] ** 2 + 3.0 * x[1],
            gradient=lambda x: (2.0 * x[0], 3.0),
        )
        self.assertEqual(provider.capabilities, frozenset({"value", "gradient"}))
        with self.assertRaises(CapabilityError):
            provider.jvp((1.0, 1.0), (1.0, 0.0))
        with self.assertRaises(CapabilityError):
            provider.hvp((1.0, 1.0), (1.0, 0.0))
        self.assertEqual(provider.gradient((3.0, 1.0)).values, (6.0, 3.0))
        # Where each callback came from: declared, or "declared_by_caller".
        self.assertEqual(provider.sources["value"], "declared_by_caller")
        labelled = ProductProvider(
            1,
            1,
            value=lambda x: x[0],
            gradient=lambda x: (1.0,),
            sources={"gradient": "analytic"},
        )
        self.assertEqual(labelled.sources["gradient"], "analytic")
        self.assertEqual(labelled.gradient((2.0,)).source, "analytic")

    def test_gradient_provider_protocol_is_structural(self) -> None:
        """An object with route and value_and_grad satisfies the protocol."""
        from uncertis.numerics import GradientProvider

        class Mine:
            """A user route."""

            route = "mine"

            def value_and_grad(self, x: Any) -> Any:
                """Return nothing useful; only the names matter to the protocol."""
                return None

        self.assertIsInstance(Mine(), GradientProvider)


class ReportContractTests(unittest.TestCase):
    """Plain-data records (section 3, 6)."""

    def test_result_evidence_digest_is_stable_and_plain(self) -> None:
        """The digest is the hashlib digest of the canonical text."""
        record = ResultEvidence("r1", "cg", "solution", status="converged")
        self.assertEqual(record.digest(), _independent_digest(record.as_dict()))
        self.assertEqual(ResultEvidence.from_json(record.canonical_json()), record)

    def test_report_survives_a_text_round_trip(self) -> None:
        """A report rebuilt from its text has the same digest."""
        report = _minimal_report()
        self.assertEqual(
            CampaignReport.from_json(report.canonical_json()).digest(), report.digest()
        )


class SolverContractTests(unittest.TestCase):
    """Constrained solves report a status from the closed vocabulary (section 3, 7)."""

    @staticmethod
    def _problem() -> Any:
        """Return min (x-2)^2 subject to x - 1 <= 0."""
        from uncertis.numerics.optimize import ConstraintBlock, NonlinearProblem

        block = ConstraintBlock(
            "inequality",
            1,
            lambda x: (x[0] - 1.0,),
            lambda x: ((1.0,),),
            hessian=lambda x, w: ((0.0,),),
            linear=True,
        )
        return NonlinearProblem(
            1,
            lambda x: (x[0] - 2.0) ** 2,
            lambda x: (2.0 * (x[0] - 2.0),),
            lambda x: ((2.0,),),
            inequality=block,
        )

    def test_status_comes_from_the_vocabulary_and_kkt_is_recorded(self) -> None:
        """Closed form: x = 1, nu = 2; kkt equals the residual recomputed here."""
        from uncertis.numerics.optimize import minimize_interior_point

        result = minimize_interior_point(self._problem(), (0.0,))
        self.assertIn(result.status, status_module.STATUSES)
        self.assertEqual(result.status, "converged")
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.x[0], 1.0, places=6)
        self.assertAlmostEqual(result.inequality_multipliers[0], 2.0, places=5)
        self._assert_kkt_is_the_residual_at_the_point(result)

    def test_not_converged_is_not_reported_converged(self) -> None:
        """One iteration is not enough: converged is False, kkt still honest."""
        from uncertis.numerics.optimize import minimize_interior_point

        result = minimize_interior_point(self._problem(), (0.0,), max_iterations=1)
        self.assertEqual(result.status, "max_iterations")
        self.assertIn(result.status, status_module.STATUSES)
        self.assertFalse(result.converged)
        self.assertFalse(status_module.is_success(result.status))
        self._assert_kkt_is_the_residual_at_the_point(result)
        self.assertGreater(result.kkt.stationarity, 1e-3)

    def _assert_kkt_is_the_residual_at_the_point(self, result: Any) -> None:
        """Recompute stationarity 2(x-2)+nu and complementarity nu(x-1)."""
        x = result.x[0]
        nu = result.inequality_multipliers[0]
        self.assertAlmostEqual(
            result.kkt.stationarity, abs(2.0 * (x - 2.0) + nu), places=9
        )
        self.assertAlmostEqual(
            result.kkt.complementarity, abs(nu * (x - 1.0)), places=9
        )
        self.assertAlmostEqual(
            result.kkt.inequality_violation, max(x - 1.0, 0.0), places=12
        )

    def test_unknown_status_is_never_a_success(self) -> None:
        """Only names of the vocabulary can succeed."""
        self.assertFalse(status_module.is_success("optimal"))
        self.assertFalse(status_module.is_success("not-a-status"))
        self.assertTrue(status_module.is_success("converged"))
        self.assertFalse(status_module.is_success("stagnation"))


# ---------------------------------------------------------------------------
# Release checklist and handoff template

TOKEN = re.compile(r"`(test|command|file): ([^`]+)`")
PATH_SUFFIXES = {".py", ".md", ".json", ".toml", ".yml", ".yaml", ".txt"}


def command_problems(command: str, root: Path) -> list[str]:
    """Return what is missing for a listed command.

    The command must start with ``python``. A script that is run, and every
    argument that names a path with a known suffix or a directory (no
    placeholder, no glob), must exist under ``root``. The module name after
    ``-m`` and flags are not paths. The command is not run.

    Args:
        command: The listed command.
        root: Repository root (possibly a temporary copy).

    Returns:
        Problems, empty when the command is well formed.

    References:
        No mathematical equation is evaluated.

    """
    try:
        words = shlex.split(command)
    except ValueError as error:
        return [f"{command}: {error}"]
    if not words or words[0] != "python":
        return [f"{command}: must start with python"]
    problems: list[str] = []
    rest = words[1:]
    script_seen = False
    index = 0
    while index < len(rest):
        word = rest[index]
        index += 1
        if word == "-m":
            index += 1
            script_seen = True
            continue
        if word.startswith("-") or "<" in word or "*" in word:
            continue
        looks_like_path = (
            Path(word).suffix in PATH_SUFFIXES or "/" in word or word == "."
        )
        if looks_like_path:
            script_seen = True
            if not (root / word).exists():
                problems.append(f"{command}: {word} does not exist")
    if not script_seen:
        problems.append(f"{command}: names no script or module")
    return problems


def checklist_problems(text: str, root: Path) -> list[str]:
    """Check every line of a checklist against the files under ``root``.

    Args:
        text: The checklist document.
        root: Repository root (possibly a temporary copy).

    Returns:
        Problems, empty when every checkable line is backed and every
        backing file, test and command target exists.

    References:
        No mathematical equation is evaluated.

    """
    problems: list[str] = []
    rows = [line for line in text.splitlines() if re.match(r"^\| G\d ", line)]
    if not rows:
        return ["no checklist rows"]
    seen_ids: set[str] = set()
    for line in rows:
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 5:
            problems.append(f"malformed row: {line[:60]}")
            continue
        line_id, backed = cells[1], cells[3]
        if line_id in seen_ids:
            problems.append(f"{line_id}: duplicate line id")
        seen_ids.add(line_id)
        tokens = TOKEN.findall(backed)
        if not tokens:
            problems.append(f"{line_id}: backed by nothing")
        for kind, value in tokens:
            value = value.strip()
            if kind == "file":
                if not (root / value).exists():
                    problems.append(f"{line_id}: file {value} does not exist")
            elif kind == "test":
                name = Path(value).name
                if not (
                    value.startswith("tests/test_")
                    and name.endswith(".py")
                    and (root / value).is_file()
                ):
                    problems.append(f"{line_id}: test {value} does not exist")
            else:
                problems += [f"{line_id}: {p}" for p in command_problems(value, root)]
    return problems


class ReleaseChecklistTests(unittest.TestCase):
    """The staged checklist is backed line by line."""

    def setUp(self) -> None:
        """Read the checklist."""
        self.text = (RELEASE_DOCS / "release-checklist.md").read_text(encoding="utf-8")

    def test_every_line_is_backed_by_an_existing_file_test_or_command(self) -> None:
        """Fixture: no problem in the committed checklist."""
        self.assertEqual(checklist_problems(self.text, ROOT), [])

    def test_all_six_gates_are_present(self) -> None:
        """G0 to G5 each have at least one line."""
        for gate in ("G0", "G1", "G2", "G3", "G4", "G5"):
            self.assertRegex(self.text, rf"(?m)^\| {gate} ")

    def test_checklist_fails_when_a_listed_file_or_command_is_missing(self) -> None:
        """Negative control on a temporary copy: delete a script, a test, a file."""
        wanted: set[str] = set()
        rows = "\n".join(
            line for line in self.text.splitlines() if re.match(r"^\| G\d ", line)
        )
        for kind, value in TOKEN.findall(rows):
            if kind in ("file", "test"):
                wanted.add(value)
            else:
                for word in shlex.split(value)[1:]:
                    if "<" in word or "*" in word or word.startswith("-"):
                        continue
                    if (ROOT / word).exists():
                        wanted.add(word)
        with tempfile.TemporaryDirectory() as directory:
            copy = Path(directory)
            for relative in wanted:
                source = ROOT / relative
                target = copy / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if source.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    shutil.copy2(source, target)
            self.assertEqual(checklist_problems(self.text, copy), [])
            (copy / "tools" / "ci_test_report.py").unlink()
            problems = checklist_problems(self.text, copy)
            self.assertTrue(any("ci_test_report.py" in p for p in problems), problems)
            (copy / "tests" / "test_architecture.py").unlink()
            problems = checklist_problems(self.text, copy)
            self.assertTrue(
                any("test_architecture.py" in p for p in problems), problems
            )
            (copy / "docs" / "sbom.cdx.json").unlink()
            problems = checklist_problems(self.text, copy)
            self.assertTrue(any("sbom.cdx.json" in p for p in problems), problems)

    def test_a_line_backed_by_nothing_and_a_bad_command_are_caught(self) -> None:
        """Rows with no token, a non-python command and a missing script fail."""
        header = "| G9 gate | G9-1 | check | {} | |"
        for backed, fragment in (
            ("prose only", "backed by nothing"),
            ("`command: make all`", "must start with python"),
            ("`command: python tools/no_such_tool.py`", "does not exist"),
            ("`test: tests/test_no_such_module.py`", "does not exist"),
            ("`file: docs/no-such-file.md`", "does not exist"),
        ):
            with self.subTest(backed=backed):
                problems = checklist_problems(header.format(backed), ROOT)
                self.assertTrue(any(fragment in p for p in problems), problems)

    def test_listed_commands_name_existing_tools(self) -> None:
        """The tools named by the commands are the ones the continuous run uses."""
        ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        for script in (
            "tools/ci_test_report.py",
            "tools/smoke_test_wheel.py",
            "tools/generate_sbom.py",
        ):
            self.assertIn(script, self.text)
            self.assertIn(script, ci)


class HandoffTemplateTests(unittest.TestCase):
    """The handoff template has the sections and the fixture matrix."""

    def setUp(self) -> None:
        """Read the template and the ledger."""
        self.text = (RELEASE_DOCS / "handoff-report-template.md").read_text(
            encoding="utf-8"
        )
        self.ledger = (
            ROOT / "docs" / "research" / "math-infrastructure-progress.md"
        ).read_text(encoding="utf-8")

    def test_required_sections(self) -> None:
        """Document 13 section E asks for each of these."""
        for heading in (
            "Commits",
            "Files",
            "Public APIs",
            "Equations and ADRs",
            "Tests and commands",
            "Measured data",
            "Implemented and verified",
            "Implemented, not verified",
            "Not done",
            "Limitations and deferred queue",
            "Assumptions and decisions",
            "Release gates",
            "Fixture matrix MI-01 to MI-58",
        ):
            self.assertRegex(self.text, rf"(?m)^## \d+\. {re.escape(heading)}$")

    def test_matrix_rows_are_the_ledger_fixtures(self) -> None:
        """The template lists exactly the fixture ids of the ledger, in order."""
        template_ids = re.findall(r"(?m)^\| (MI-\d\d) \|", self.text)
        ledger_ids = re.findall(r"(?m)^\| (MI-\d\d) \|", self.ledger)
        self.assertEqual(len(ledger_ids), 58)
        self.assertEqual(template_ids, ledger_ids)
        self.assertEqual(template_ids, [f"MI-{n:02d}" for n in range(1, 59)])

    def test_status_vocabulary_is_stated(self) -> None:
        """The four statuses of document 13 are named."""
        for word in ("pass", "fail", "skip", "not implemented"):
            self.assertIn(f"`{word}`", self.text)


if __name__ == "__main__":
    unittest.main()
