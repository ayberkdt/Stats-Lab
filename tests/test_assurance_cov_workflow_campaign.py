"""Boundary tests for the refusal and integrity branches of ``ExperimentCampaign``.

``test_workflow_campaign.py`` walks the stage machine on its main path. These
tests drive what that walk leaves out: the model registry, every refusal of an
invalid input (which must be recorded as a blocked attempt and leave the state
where it was), the Monte Carlo disagreement warning, reports of campaigns in
unusual states, and the checks of ``from_json`` against a record that was
edited and re-hashed so that only the targeted check can fire.

Expected values come from closed forms stated in each docstring: the ordinary
least-squares line of a subset of runs computed from its normal equations in
exact rational arithmetic, and the SHA-256 chain of the saved record
recomputed here from its published layout (sorted-key compact JSON).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import unittest
from datetime import date
from fractions import Fraction

from uncertis.measurement import (
    CalibrationCertificate,
    TraceabilityGraph,
    TraceabilityNode,
)
from uncertis.workflow import (
    CampaignBudget,
    CampaignBudgetError,
    CampaignInputError,
    CampaignIntegrityError,
    CampaignState,
    CampaignTransitionError,
    ExperimentCampaign,
    ModelReference,
    ModelRegistry,
    QCPolicy,
)

S = CampaignState
SCHEMA = ("record_id", "run_id", "reference", "indication", "unit", "session")
LEVELS = (1.0, 2.0, 3.0, 4.0)
HELD_OUT = (2.5,)
GENESIS = "0" * 64


def csv_for(plan: dict, *, shift: float = 0.0) -> str:
    """Return the raw CSV of a plan: ``z = 2 x + 1`` plus a small wiggle.

    Args:
        plan: Plan record of the campaign.
        shift: Added to every reference column entry (to disagree with the plan).

    """
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow([*SCHEMA, "status"])
    for run in plan["runs"]:
        p = run["position"]
        z = 2.0 * run["level"] + 1.0 + 0.2 * math.sin(3.0 * p + 1.0)
        writer.writerow(
            [
                f"R{p:03d}",
                run["run_id"],
                f"{run['level'] + shift:g}",
                f"{z:.6f}",
                "K",
                f"S{p % 2 + 1}",
                "ok",
            ]
        )
    return out.getvalue()


def fresh(budget: float | None = None, **kwargs) -> ExperimentCampaign:  # type: ignore[no-untyped-def]
    """Return a draft campaign of the synthetic kelvin case."""
    args = {
        "objective": {"target_u": 0.25},
        "seed": 7,
        "budget": CampaignBudget(cost=budget),
        "unit": "K",
        "reference_unit": "K",
        "synthetic": True,
    }
    args.update(kwargs)
    return ExperimentCampaign("cov-test", **args)  # type: ignore[arg-type]


def to_protocol(campaign: ExperimentCampaign) -> ExperimentCampaign:
    """Run feasibility and protocol registration."""
    campaign.assess_feasibility(sigma=1.0, shared_u=0.2, targets=(0.25, 0.2))
    campaign.register_protocol(approved_by="tester", description="unit")
    return campaign


def to_ingest(campaign: ExperimentCampaign) -> ExperimentCampaign:
    """Issue a plan with held-out levels and ingest its data."""
    to_protocol(campaign)
    plan = campaign.issue_plan(
        LEVELS,
        3,
        validation_levels=HELD_OUT,
        validation_replicates=2,
        cost_per_run=0.01,
    )
    campaign.ingest(csv_for(dict(plan)), plan_id=plan["plan_id"], schema=SCHEMA)
    return campaign


def to_calibration(campaign: ExperimentCampaign, **kwargs) -> ExperimentCampaign:  # type: ignore[no-untyped-def]
    """Review quality and fit the line (``kwargs`` go to ``calibrate``)."""
    to_ingest(campaign)
    campaign.review_quality(QCPolicy())
    campaign.calibrate(**kwargs)
    return campaign


def run_ids(campaign: ExperimentCampaign, role: str) -> list[str]:
    """Return the run identifiers of the last plan with the given role."""
    return [r["run_id"] for r in campaign.plans()[-1]["runs"] if r["role"] == role]


def refused(case: unittest.TestCase, campaign, call, *args, **kwargs) -> str:  # type: ignore[no-untyped-def]
    """Call a stage that must be refused; check the refusal is recorded; return text.

    A refused input appends one ``blocked`` event and leaves the state alone.
    """
    state = campaign.state
    before = campaign.ledger().blocked_attempts
    with case.assertRaises(CampaignInputError) as caught:
        call(*args, **kwargs)
    case.assertEqual(campaign.state, state)
    case.assertEqual(campaign.ledger().blocked_attempts, before + 1)
    case.assertEqual(campaign.events[-1].kind, "blocked")
    return str(caught.exception)


def expired_chain() -> TraceabilityGraph:
    """Return a one-certificate chain for the instrument ``REF``."""
    nodes = [
        TraceabilityNode("NMI", 0.01, "K"),
        TraceabilityNode("REF", 0.05, "K", "NMI"),
    ]
    cert = CalibrationCertificate(
        "C1",
        "REF",
        "NMI",
        "lab",
        date(2025, 1, 1),
        date(2025, 1, 1),
        date(2025, 12, 31),
        "temperature",
        "K",
        0.0,
        10.0,
        0.05,
        2.0,
        digest="d",
    )
    return TraceabilityGraph(nodes, [cert])


class RegistryTests(unittest.TestCase):
    """Model registry and campaign name."""

    def test_registration_refuses_blank_and_duplicate_keys(self) -> None:
        """Blank identifiers or versions and a repeated pair raise ``ValueError``."""
        registry = ModelRegistry()
        registry.register("m", "1", lambda: 0)
        with self.assertRaisesRegex(ValueError, "must be non-empty"):
            registry.register(" ", "1", lambda: 0)
        with self.assertRaisesRegex(ValueError, "must be non-empty"):
            registry.register("m", "", lambda: 0)
        with self.assertRaisesRegex(ValueError, "already registered"):
            registry.register("m", "1", lambda: 1)

    def test_resolving_an_unregistered_model_names_it(self) -> None:
        """An unknown identifier and version raise ``KeyError`` with both names."""
        registry = ModelRegistry()
        registry.register("m", "1", lambda: 0)
        with self.assertRaisesRegex(KeyError, "model m 2 is not registered"):
            registry.resolve(ModelReference("m", "2"))

    def test_blank_campaign_name_is_refused(self) -> None:
        """A campaign needs a non-blank name."""
        with self.assertRaisesRegex(ValueError, "name must be non-empty"):
            ExperimentCampaign("  ", objective={}, seed=1)

    def test_model_role_without_a_registry_cannot_be_resolved(self) -> None:
        """Asking a campaign without a registry for a model raises."""
        with self.assertRaisesRegex(CampaignInputError, "cannot be resolved"):
            fresh().model("forward")


class PlanningRefusalTests(unittest.TestCase):
    """Invalid inputs of the feasibility, protocol and plan stages."""

    def test_feasibility_refusals_name_the_reason(self) -> None:
        """No target, a negative sigma and a non-number are refused and recorded."""
        campaign = fresh()
        text = refused(
            self, campaign, campaign.assess_feasibility,
            sigma=1.0, shared_u=0.2, targets=(),
        )  # fmt: skip
        self.assertIn("at least one target", text)
        text = refused(
            self, campaign, campaign.assess_feasibility,
            sigma=-1.0, shared_u=0.2, targets=(0.25,),
        )  # fmt: skip
        self.assertIn("sigma must be positive", text)
        text = refused(
            self, campaign, campaign.assess_feasibility,
            sigma="a", shared_u=0.2, targets=(0.25,),
        )  # fmt: skip
        self.assertIn("sigma must be a real number", text)
        self.assertEqual(campaign.state, S.DRAFT)

    def test_protocol_needs_an_approver_and_a_description(self) -> None:
        """A blank approver is refused and the campaign stays feasibility-assessed."""
        campaign = fresh()
        campaign.assess_feasibility(sigma=1.0, shared_u=0.2, targets=(0.25,))
        text = refused(
            self, campaign, campaign.register_protocol,
            approved_by=" ", description="d",
        )  # fmt: skip
        self.assertIn("approved_by and description", text)
        text = refused(
            self, campaign, campaign.register_protocol,
            approved_by="a", description="",
        )  # fmt: skip
        self.assertIn("approved_by and description", text)
        self.assertEqual(campaign.state, S.FEASIBILITY_ASSESSED)

    def test_plan_refusals(self) -> None:
        """Bad cost, shared levels and a bad validation replicate count are refused."""
        campaign = to_protocol(fresh())
        for cost in (-1.0, math.nan, math.inf):
            text = refused(
                self, campaign, campaign.issue_plan, LEVELS, 3, cost_per_run=cost
            )
            self.assertIn("cost_per_run must be finite and non-negative", text)
        text = refused(
            self, campaign, campaign.issue_plan, LEVELS, 3, validation_levels=(1.0,)
        )
        self.assertIn("must be distinct", text)
        for replicates in (5, 0, 1.5):
            text = refused(
                self, campaign, campaign.issue_plan, LEVELS, 3,
                validation_levels=(2.5,), validation_replicates=replicates,
            )  # fmt: skip
            self.assertIn("validation_replicates must be between 1 and", text)
        self.assertEqual(campaign.plans(), ())

    def test_plan_levels_outside_the_approved_range_are_refused(self) -> None:
        """A ``reference_range`` constraint refuses a level outside ``[0.5, 3.5]``."""
        campaign = to_protocol(fresh(constraints={"reference_range": (0.5, 3.5)}))
        text = refused(self, campaign, campaign.issue_plan, LEVELS, 3)
        self.assertIn("outside the approved range", text)
        plan = campaign.issue_plan((1.0, 2.0, 3.0), 3)
        self.assertEqual(plan["plan_id"], "P1")


class IngestAndReviewTests(unittest.TestCase):
    """Warnings and refusals of ingestion and the quality review."""

    def test_reference_that_differs_from_the_plan_is_a_warning(self) -> None:
        """A reference 0.5 above the planned level warns; it does not refuse."""
        campaign = to_protocol(fresh())
        plan = campaign.issue_plan(LEVELS, 3)
        batch = campaign.ingest(
            csv_for(dict(plan), shift=0.5), plan_id="P1", schema=SCHEMA
        )
        self.assertEqual(len(batch["warnings"]), len(plan["runs"]))
        self.assertTrue(
            all("differs from the planned level" in w for w in batch["warnings"])
        )
        self.assertEqual(campaign.state, S.DATA_INGESTED)

    def test_actual_cost_must_be_finite_and_non_negative(self) -> None:
        """A negative or nan actual cost is refused; the data are not stored."""
        campaign = to_protocol(fresh())
        plan = campaign.issue_plan(LEVELS, 3)
        for cost in (-0.1, math.nan):
            text = refused(
                self, campaign, campaign.ingest, csv_for(dict(plan)),
                plan_id="P1", schema=SCHEMA, actual_cost=cost,
            )  # fmt: skip
            self.assertIn("actual_cost must be finite and non-negative", text)
        self.assertEqual(campaign.state, S.PLAN_ISSUED)
        self.assertEqual(campaign.observations, ())

    def test_quality_policy_out_of_range_is_refused(self) -> None:
        """Each of the three policy bounds is checked."""
        campaign = to_ingest(fresh())
        for policy in (
            QCPolicy(min_complete_fraction=1.5),
            QCPolicy(max_abs_order_correlation=0.0),
            QCPolicy(certificate_policy="ignore"),
        ):
            text = refused(self, campaign, campaign.review_quality, policy)
            self.assertIn("quality policy is out of range", text)
        self.assertEqual(campaign.state, S.DATA_INGESTED)

    def test_certificate_check_needs_an_instrument_and_a_known_one(self) -> None:
        """A chain without instrument or date, or an unknown instrument, is refused."""
        campaign = to_ingest(fresh())
        text = refused(
            self, campaign, campaign.review_quality, QCPolicy(),
            traceability=expired_chain(),
        )  # fmt: skip
        self.assertIn("instrument_id and when are required", text)
        text = refused(
            self, campaign, campaign.review_quality, QCPolicy(),
            traceability=expired_chain(), instrument_id="NOPE",
            when=date(2025, 6, 1),
        )  # fmt: skip
        self.assertIn("unknown node NOPE", text)

    def test_review_counts_only_plans_of_the_current_protocol_version(self) -> None:
        """After an amendment the order correlation of the old plan is not reported."""
        campaign = to_protocol(fresh())
        campaign.issue_plan(LEVELS, 3)
        campaign.amend_protocol(approved_by="tester", reason="new range")
        plan = campaign.issue_plan(LEVELS, 3)
        self.assertEqual(plan["plan_id"], "P2")
        campaign.ingest(csv_for(dict(plan)), plan_id="P2", schema=SCHEMA)
        review = campaign.review_quality(QCPolicy())
        self.assertEqual(set(review["order_correlation"]), {"P2"})


class CalibrationRefusalTests(unittest.TestCase):
    """Inputs of ``calibrate``, ``infer`` and ``infer_bayesian``."""

    def setUp(self) -> None:
        """Move a campaign to the reviewed state."""
        self.campaign = to_ingest(fresh())
        self.campaign.review_quality(QCPolicy())

    def test_unknown_method_and_degenerate_york_inputs_are_refused(self) -> None:
        """An unknown method and a York fit with zero weights are recorded refusals."""
        c = self.campaign
        self.assertIn(
            "unknown method 'foo'", refused(self, c, c.calibrate, method="foo")
        )
        text = refused(
            self, c, c.calibrate, method="york", u_reference=0.0, u_indication=0.0
        )
        self.assertIn("york fit failed on its inputs", text)
        self.assertEqual(c.state, S.QC_REVIEWED)

    def test_run_selection_must_be_calibration_runs(self) -> None:
        """Held-out runs are named in the refusal and need reclassifying first."""
        c = self.campaign
        held = run_ids(c, "validation")
        text = refused(self, c, c.calibrate, run_ids=held)
        self.assertIn("held out for validation, reclassify them first", text)
        text = refused(self, c, c.calibrate, run_ids=["P1-nope"])
        self.assertNotIn("held out", text)
        text = refused(self, c, c.calibrate, run_ids=run_ids(c, "calibration")[:2])
        self.assertIn("cannot determine a calibration line", text)

    def test_fit_of_a_subset_equals_the_normal_equations(self) -> None:
        """Calibrating on six chosen runs gives the least-squares line of those runs.

        The slope is ``S_xz / S_xx`` and the intercept ``mean(z) - slope mean(x)``,
        evaluated in exact rational arithmetic on the indications as written in the
        file (six decimals); the fit's float sums agree to 1e-12.
        """
        c = self.campaign
        chosen = run_ids(c, "calibration")[:6]
        record = c.calibrate(run_ids=chosen)
        rows = [o.record for o in c.observations if o.record.run_id in chosen]
        xs = [Fraction(str(r.reference)) for r in rows]
        zs = [Fraction(f"{r.indication:.6f}") for r in rows]
        n = len(xs)
        mx, mz = sum(xs) / n, sum(zs) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        sxz = sum((x - mx) * (z - mz) for x, z in zip(xs, zs, strict=True))
        slope = sxz / sxx
        self.assertEqual(record["n"], 6)
        self.assertAlmostEqual(record["fit"]["slope"], float(slope), delta=1e-12)
        self.assertAlmostEqual(
            record["fit"]["intercept"], float(mz - slope * mx), delta=1e-12
        )

    def test_stages_that_need_a_primary_fit_refuse_without_one(self) -> None:
        """A fit fitted with ``primary=False`` cannot feed inference or validation."""
        c = self.campaign
        c.calibrate(primary=False)
        self.assertEqual(c.state, S.INFERENCE_COMPLETE)
        self.assertIn(
            "primary fit with a covariance",
            refused(self, c, c.infer, indication=7.0, u_indication=0.1),
        )
        self.assertIn(
            "primary fit with a covariance",
            refused(self, c, c.validate, limit=3.0, u_indication=0.2),
        )
        self.assertIn(
            "calibration fit is required first",
            refused(
                self, c, c.infer_bayesian, prior_mean=(0, 0),
                prior_scale=((10, 0), (0, 10)), prior_shape=2.0, prior_rate=1.0,
            ),
        )  # fmt: skip

    def test_the_report_of_a_campaign_without_primary_fit_has_no_residuals(
        self,
    ) -> None:
        """Without a primary fit there is no residual list by session."""
        c = self.campaign
        c.calibrate(primary=False)
        text = c.to_markdown()
        self.assertIn("| ols |", text)
        self.assertNotIn("(primary)", text)
        self.assertNotIn("Residuals of the primary fit", text)

    def test_inference_options(self) -> None:
        """A negative or nan reference offset is refused; the MC gap warning is exact.

        The warning appears if and only if the stored relative gap between the
        first-order and the Monte Carlo uncertainty exceeds one per cent, and then
        carries the signed percentage.
        """
        c = self.campaign
        c.calibrate()
        for offset in (-0.1, math.nan):
            text = refused(
                self, c, c.infer, indication=7.0, u_indication=0.1,
                u_reference_offset=offset,
            )  # fmt: skip
            self.assertIn("u_reference_offset must be finite and non-negative", text)
        seen = set()
        for u_indication in (0.5, 5.0):
            found = c.infer(
                indication=7.0, u_indication=u_indication, monte_carlo_draws=2000
            )
            gap = found["relative_gap"]
            message = f"first-order uncertainty is {gap:+.1%} off the Monte Carlo value"
            self.assertEqual(message in found["warnings"], abs(gap) > 0.01)
            seen.add(abs(gap) > 0.01)
        self.assertEqual(seen, {True, False})

    def test_bayesian_inference_needs_three_records_at_two_levels(self) -> None:
        """One calibration run is too few; a held-out run is not a calibration run."""
        c = self.campaign
        c.calibrate()
        prior = dict(
            prior_mean=(0.0, 0.0), prior_scale=((10.0, 0.0), (0.0, 10.0)),
            prior_shape=2.0, prior_rate=1.0,
        )  # fmt: skip
        text = refused(
            self, c, c.infer_bayesian, run_ids=run_ids(c, "calibration")[:1], **prior
        )
        self.assertIn("1 usable records at 1 levels cannot determine", text)
        text = refused(
            self, c, c.infer_bayesian, run_ids=run_ids(c, "validation"), **prior
        )
        self.assertIn("are not calibration runs", text)


class ValidationDecisionTests(unittest.TestCase):
    """Refusals of validation, conformity, decision and proposal stages."""

    def test_validation_arguments_are_checked(self) -> None:
        """A non-positive limit and a negative uncertainty are refused."""
        c = to_calibration(fresh())
        self.assertIn(
            "limit must be positive",
            refused(self, c, c.validate, limit=-1.0, u_indication=0.2),
        )
        self.assertIn(
            "uncertainties must be non-negative",
            refused(self, c, c.validate, limit=3.0, u_indication=-0.2),
        )
        self.assertEqual(c.state, S.INFERENCE_COMPLETE)

    def test_conformity_needs_an_inference_a_valid_index_and_a_valid_rule(self) -> None:
        """No inference, a bad index and inverted thresholds are refused."""
        c = to_calibration(fresh())
        c.validate(limit=3.0, u_indication=0.2)
        rule = dict(upper=4.0, accept_threshold=0.9, reject_threshold=0.1)
        self.assertIn(
            "no inference to decide on", refused(self, c, c.assess_conformity, **rule)
        )
        c.infer(indication=7.0, u_indication=0.1)
        self.assertIn(
            "no inference number 5",
            refused(self, c, c.assess_conformity, inference=5, **rule),
        )
        self.assertIn(
            "thresholds need 0 <= reject_threshold < accept_threshold <= 1",
            refused(
                self, c, c.assess_conformity, upper=4.0,
                accept_threshold=0.1, reject_threshold=0.9,
            ),
        )  # fmt: skip
        self.assertEqual(c.state, S.VALIDATION_EVALUATED)

    def test_decision_and_proposal_inputs(self) -> None:
        """A blank decider, no option and an invalid option are refused."""
        c = to_calibration(fresh())
        c.infer(indication=7.0, u_indication=0.1)
        c.validate(limit=3.0, u_indication=0.2)
        c.assess_conformity(upper=4.0, accept_threshold=0.9, reject_threshold=0.1)
        self.assertIn(
            "decided_by and text are required",
            refused(self, c, c.record_decision, decided_by=" ", text="x"),
        )
        c.record_decision(decided_by="tester", text="hold")
        numbers = dict(
            prior_mean=0.3, prior_variance=1.0, repeat_variance=1.0,
            shared_offset_variance=0.5, calibration_variance=0.05,
            cost_per_repeat=0.002, cost_per_calibration=0.01,
        )  # fmt: skip
        self.assertIn(
            "at least one option is required",
            refused(self, c, c.propose_next, options={}, **numbers),
        )
        self.assertIn(
            "repeats must be positive and calibrations non-negative",
            refused(self, c, c.propose_next, options={"a": (0, 0)}, **numbers),
        )
        self.assertEqual(c.state, S.DECISION_RECORDED)


class LedgerAndClosingTests(unittest.TestCase):
    """Charges and the free-text reasons of the closing stages."""

    def test_charges_are_validated_and_limited_by_the_budget(self) -> None:
        """Negative or nan amounts are refused; the budget limits the sum of charges.

        With a cost budget of 0.5, a charge of 0.3 fits, a second of 0.3 would
        bring the total to 0.6 and is refused as a budget error with nothing
        charged.
        """
        c = to_protocol(fresh(budget=0.5))
        for kwargs in (
            {"cost": -1.0},
            {"cost": math.nan},
            {"evaluations": -1},
        ):
            text = refused(self, c, c.charge, **kwargs)
            self.assertIn("amounts must be finite and non-negative", text)
        c.charge(cost=0.3)
        with self.assertRaisesRegex(
            CampaignBudgetError, "cost budget would be exceeded"
        ):
            c.charge(cost=0.3)
        self.assertAlmostEqual(c.ledger().actual_cost, 0.3, delta=1e-15)

    def test_closing_stages_need_a_reason(self) -> None:
        """Declaring incomplete, closing and aborting refuse blank reasons."""
        c = to_ingest(fresh())
        self.assertIn(
            "a reason is required", refused(self, c, c.declare_incomplete, "  ")
        )
        c.declare_incomplete("instrument failed")
        self.assertIn("a reason is required", refused(self, c, c.close, " "))
        self.assertIn("a reason and a name", refused(self, c, c.abort, "r", by=" "))
        self.assertIn("a reason and a name", refused(self, c, c.abort, " ", by="b"))
        c.close("done")
        self.assertEqual(c.state, S.CLOSED)
        with self.assertRaises(CampaignTransitionError):
            c.abort("late", by="b")


class ReportTests(unittest.TestCase):
    """Report of a draft campaign that is not synthetic."""

    def test_draft_report_has_no_synthetic_banner_and_no_feasibility_section(
        self,
    ) -> None:
        """A real-data draft prints neither the synthetic notice nor feasibility."""
        text = fresh(synthetic=False).to_markdown()
        self.assertNotIn("Synthetic case", text)
        self.assertNotIn("## Feasibility", text)
        self.assertIn("State: **draft**", text)
        self.assertIn("**Synthetic case.**", fresh(synthetic=True).to_markdown())


def digest(value: object) -> str:
    """Return the SHA-256 of sorted-key compact JSON, the layout of the record."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rechain(events: list[dict], start: int) -> None:
    """Recompute the hash chain of ``events`` from index ``start`` onward.

    The event hash covers the sequence, kind, both states, the payload and the
    previous hash.
    """
    for i in range(start, len(events)):
        e = events[i]
        e["previous_sha256"] = GENESIS if i == 0 else events[i - 1]["event_sha256"]
        e["event_sha256"] = digest(
            {
                "sequence": e["sequence"],
                "kind": e["kind"],
                "before": e["state_before"],
                "after": e["state_after"],
                "payload": e["payload"],
                "previous": e["previous_sha256"],
            }
        )


class ResumeIntegrityTests(unittest.TestCase):
    """``from_json`` refuses a record edited so that exactly one check fails."""

    @classmethod
    def setUpClass(cls) -> None:
        """Save a campaign that has a Bayesian event."""
        c = to_calibration(fresh())
        c.infer_bayesian(
            prior_mean=(0.0, 0.0),
            prior_scale=((10.0, 0.0), (0.0, 10.0)),
            prior_shape=2.0,
            prior_rate=1.0,
        )
        cls.text = c.to_json()

    def load(self) -> dict:
        """Return a fresh parsed copy of the saved record."""
        return json.loads(self.text)

    def refuse(self, data: dict, fragment: str) -> None:
        """Assert that resuming ``data`` raises an error that names ``fragment``."""
        with self.assertRaisesRegex(CampaignIntegrityError, fragment):
            ExperimentCampaign.from_json(json.dumps(data))

    def test_untouched_record_resumes(self) -> None:
        """The baseline: the saved text resumes into the same head hash."""
        resumed = ExperimentCampaign.from_json(self.text)
        self.assertEqual(resumed.head_sha256, self.load()["head_sha256"])

    def test_configuration_that_does_not_round_trip(self) -> None:
        """An extra configuration key with a matching hash is not a configuration."""
        data = self.load()
        data["config"]["extra"] = 1
        data["config_sha256"] = digest(data["config"])
        self.refuse(data, "configuration does not round-trip")

    def test_first_event_must_match_the_configuration(self) -> None:
        """A seed changed together with its hash leaves the creation event stale."""
        data = self.load()
        data["config"]["seed"] = 8
        data["config_sha256"] = digest(data["config"])
        self.refuse(data, "first event does not match the configuration")
        data = self.load()
        data["events"] = []
        self.refuse(data, "first event does not match the configuration")

    def test_evidence_hash_is_checked(self) -> None:
        """A changed evidence hash is refused after the replay."""
        data = self.load()
        data["evidence_sha256"] = GENESIS
        self.refuse(data, "evidence hash mismatch")

    def test_malformed_event_and_non_mapping_event(self) -> None:
        """A non-numeric sequence and an event that is not a mapping are refused."""
        data = self.load()
        data["events"][1]["sequence"] = "x"
        self.refuse(data, "malformed event")
        data = self.load()
        data["events"][1] = [1, 2]
        self.refuse(data, "malformed event: not a mapping")

    def test_broken_chain(self) -> None:
        """An event that names the wrong predecessor hash is refused."""
        data = self.load()
        data["events"][2]["previous_sha256"] = "f" * 64
        self.refuse(data, "event 2: broken hash chain")

    def test_wrong_state_before(self) -> None:
        """A re-hashed event that starts in the wrong state is refused."""
        data = self.load()
        data["events"][1]["state_before"] = S.PLAN_ISSUED.value
        rechain(data["events"], 1)
        self.refuse(data, "event 1: wrong state")

    def test_illegal_transition(self) -> None:
        """A re-hashed event that jumps from draft to closed is refused."""
        data = self.load()
        data["events"][1]["state_after"] = S.CLOSED.value
        rechain(data["events"], 1)
        self.refuse(data, "event 1: illegal transition")

    def test_bayesian_event_that_cannot_be_recomputed(self) -> None:
        """A re-hashed Bayesian event with a one-entry prior mean is refused."""
        data = self.load()
        index = next(i for i, e in enumerate(data["events"]) if e["kind"] == "bayes")
        data["events"][index]["payload"]["inputs"]["prior_mean"] = [0.0]
        rechain(data["events"], index)
        self.refuse(data, f"event {index}: bayes cannot be recomputed")


if __name__ == "__main__":
    unittest.main()
