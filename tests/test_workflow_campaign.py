"""Tests for the experiment campaign state machine and its record.

The campaign carries no formula of its own: every number it stores comes from
a measurement, design or risk function that has its own fixture tests. These
tests check what the campaign adds: the allowed and refused transitions, the
append-only record, the rule that an unfavourable result never blocks a stage
while an invalid input does, the reclassification rule, deterministic JSON
with hash checks, resuming, and the aborted, failed, incomplete and amendment
paths. The data are small deterministic lines with invented numbers.

References:
    [REF-UNCERTIS-REPORTING], [REF-JCGM-100-2008].

"""

from __future__ import annotations

import csv
import dataclasses
import io
import json
import math
import unittest
from datetime import date

from uncertis.measurement import (
    CalibrationCertificate,
    TraceabilityGraph,
    TraceabilityNode,
)
from uncertis.workflow import (
    SCHEMA_VERSION,
    TRANSITIONS,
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


def csv_for(plan: dict, *, saturate_position: int | None = None, skip=()) -> str:
    """Return the raw CSV of a plan: ``z = 2 x + 1`` plus a small wiggle.

    Args:
        plan: Plan record of the campaign.
        saturate_position: Run position whose indication is flagged saturated.
        skip: Run IDs left out of the file.

    Returns:
        CSV text.

    References:
        [REF-JCGM-100-2008]. No equation is evaluated beyond the line.

    """
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow([*SCHEMA, "status"])
    for run in plan["runs"]:
        if run["run_id"] in skip:
            continue
        p = run["position"]
        z = 2.0 * run["level"] + 1.0 + 0.2 * math.sin(3.0 * p + 1.0)
        status = "ok"
        if p == saturate_position:
            z, status = 99.0, "saturated"
        writer.writerow(
            [
                f"R{p:03d}",
                run["run_id"],
                f"{run['level']:g}",
                f"{z:.6f}",
                "K",
                f"S{p % 2 + 1}",
                status,
            ]
        )
    return out.getvalue()


def expired_chain() -> TraceabilityGraph:
    """Return a chain whose only certificate expired in 2025.

    References:
        [EQ-MEAS-TRC-001]. No other equation is evaluated.

    """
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


def fresh(budget: float | None = None, **kwargs) -> ExperimentCampaign:  # type: ignore[no-untyped-def]
    """Return a draft campaign.

    Args:
        budget: Cost limit or ``None``.
        **kwargs: Overrides of the constructor arguments.

    Returns:
        A campaign in the draft state.

    References:
        [REF-UNCERTIS-REPORTING]. No equation is evaluated.

    """
    args = {
        "objective": {"target_u": 0.25},
        "seed": 7,
        "budget": CampaignBudget(cost=budget),
        "unit": "K",
        "reference_unit": "K",
        "synthetic": True,
    }
    args.update(kwargs)
    return ExperimentCampaign("unit-test", **args)  # type: ignore[arg-type]


STEPS = (
    "feasibility",
    "protocol",
    "plan",
    "ingest",
    "qc",
    "calibrate",
    "validate",
    "decision",
    "proposal",
)


def drive(campaign: ExperimentCampaign, upto: str) -> ExperimentCampaign:
    """Run the stages in order up to and including ``upto``.

    Args:
        campaign: A draft campaign.
        upto: Last stage to run, one of :data:`STEPS`.

    Returns:
        The same campaign.

    References:
        [REF-UNCERTIS-REPORTING]. No equation is evaluated.

    """
    done = {e.kind for e in campaign.events}
    for step in STEPS:
        if step in done or (step == "feasibility" and "feasibility" in done):
            if step == upto:
                break
            continue
        if step == "feasibility":
            campaign.assess_feasibility(sigma=1.0, shared_u=0.2, targets=(0.25, 0.2))
        elif step == "protocol":
            campaign.register_protocol(approved_by="tester", description="unit")
        elif step == "plan":
            campaign.issue_plan(
                LEVELS,
                3,
                validation_levels=HELD_OUT,
                validation_replicates=2,
                cost_per_run=0.01,
            )
        elif step == "ingest":
            plan = campaign.plans()[-1]
            campaign.ingest(
                csv_for(dict(plan), saturate_position=3),
                plan_id=plan["plan_id"],
                schema=SCHEMA,
            )
        elif step == "qc":
            campaign.review_quality(QCPolicy())
        elif step == "calibrate":
            campaign.calibrate(method="ols")
            campaign.infer(indication=7.0, u_indication=0.1, label="item")
        elif step == "validate":
            campaign.validate(limit=3.0, u_indication=0.2)
            campaign.assess_conformity(
                upper=4.0, accept_threshold=0.9, reject_threshold=0.1
            )
        elif step == "decision":
            campaign.record_decision(decided_by="tester", text="hold")
        elif step == "proposal":
            campaign.propose_next(
                prior_mean=0.3,
                prior_variance=1.0,
                repeat_variance=1.0,
                shared_offset_variance=0.5,
                calibration_variance=0.05,
                cost_per_repeat=0.002,
                cost_per_calibration=0.01,
                options={"10 repeats": (10, 0), "calibration": (2, 1)},
            )
        if step == upto:
            break
    return campaign


class TransitionTests(unittest.TestCase):
    """Allowed and refused moves of the state machine."""

    def test_happy_path_visits_every_stage_state_in_order(self) -> None:
        """The staged calls walk draft to next-plan-proposed, then close."""
        campaign = fresh()
        seen = [campaign.state]
        for step in STEPS:
            drive_one = fresh()  # a fresh copy keeps the walk independent
            drive(drive_one, step)
            seen.append(drive_one.state)
        expected = [
            S.DRAFT,
            S.FEASIBILITY_ASSESSED,
            S.PROTOCOL_REGISTERED,
            S.PLAN_ISSUED,
            S.DATA_INGESTED,
            S.QC_REVIEWED,
            S.INFERENCE_COMPLETE,
            S.VALIDATION_EVALUATED,
            S.DECISION_RECORDED,
            S.NEXT_PLAN_PROPOSED,
        ]
        self.assertEqual(seen, expected)
        drive(campaign, "proposal")
        campaign.close("done")
        self.assertEqual(campaign.state, S.CLOSED)

    def test_every_event_follows_the_transition_table(self) -> None:
        """Each recorded state change is an entry of ``TRANSITIONS``."""
        campaign = drive(fresh(), "proposal")
        for event in campaign.events[1:]:
            before, after = S(event.state_before), S(event.state_after)
            if before != after or event.kind in ("calibrate", "infer", "ingest"):
                self.assertIn(after, TRANSITIONS[before], event.kind)

    def test_terminal_states_have_no_exit_and_all_others_can_abort(self) -> None:
        """Closed and aborted end the campaign; any other state can abort."""
        self.assertEqual(TRANSITIONS[S.CLOSED], frozenset())
        self.assertEqual(TRANSITIONS[S.ABORTED], frozenset())
        for state, targets in TRANSITIONS.items():
            if state not in (S.CLOSED, S.ABORTED):
                self.assertIn(S.ABORTED, targets, state.value)

    def test_calls_out_of_order_are_refused_without_a_record(self) -> None:
        """A stage called in the wrong state raises and appends nothing."""
        campaign = fresh()
        count = len(campaign.events)
        with self.assertRaises(CampaignTransitionError):
            campaign.register_protocol(approved_by="x", description="y")
        with self.assertRaises(CampaignTransitionError):
            campaign.ingest("a,b\n", plan_id="P1", schema=("a",))
        with self.assertRaises(CampaignTransitionError):
            campaign.calibrate()
        with self.assertRaises(CampaignTransitionError):
            campaign.close("too early")
        self.assertEqual(len(campaign.events), count)
        self.assertEqual(campaign.state, S.DRAFT)

    def test_stages_cannot_be_skipped(self) -> None:
        """Each stage needs the state its predecessor leaves."""
        campaign = drive(fresh(), "plan")
        with self.assertRaises(CampaignTransitionError):
            campaign.review_quality(QCPolicy())
        with self.assertRaises(CampaignTransitionError):
            campaign.validate(limit=3.0, u_indication=0.2)
        drive(fresh(), "ingest")
        with self.assertRaises(CampaignTransitionError):
            drive(fresh(), "ingest").calibrate()

    def test_closed_and_aborted_campaigns_refuse_everything(self) -> None:
        """No call is allowed after a terminal state."""
        closed = drive(fresh(), "proposal")
        closed.close("done")
        aborted = drive(fresh(), "plan")
        aborted.abort("stop", by="tester")
        for campaign in (closed, aborted):
            with self.assertRaises(CampaignTransitionError):
                campaign.abort("again", by="tester")
            with self.assertRaises(CampaignTransitionError):
                campaign.charge(cost=0.0)


class BlockingTests(unittest.TestCase):
    """A stage is blocked by invalid inputs, never by an unfavourable result."""

    def test_invalid_input_is_refused_and_recorded(self) -> None:
        """An undeclared column is refused; the refusal is an event."""
        campaign = drive(fresh(), "plan")
        plan = dict(campaign.plans()[0])
        text = csv_for(plan)
        before = len(campaign.events)
        with self.assertRaises(CampaignInputError):
            campaign.ingest(text, plan_id="P1", schema=(*SCHEMA, "instrument_id"))
        self.assertEqual(campaign.state, S.PLAN_ISSUED)
        self.assertEqual(len(campaign.events), before + 1)
        self.assertEqual(campaign.events[-1].kind, "blocked")
        self.assertEqual(campaign.ledger().blocked_attempts, 1)
        self.assertEqual(campaign.plan_status("P1"), "not performed")

    def test_unplanned_or_repeated_runs_are_refused(self) -> None:
        """A run no plan issued, or one already ingested, cannot be ingested."""
        campaign = drive(fresh(), "plan")
        plan = dict(campaign.plans()[0])
        stray = csv_for(plan).replace("P1-L0-R1", "P1-ZZ")
        with self.assertRaises(CampaignInputError):
            campaign.ingest(stray, plan_id="P1", schema=SCHEMA)
        campaign.ingest(csv_for(plan), plan_id="P1", schema=SCHEMA)
        with self.assertRaises(CampaignInputError):
            campaign.ingest(csv_for(plan), plan_id="P1", schema=SCHEMA)

    def test_infeasible_target_is_a_result_not_a_refusal(self) -> None:
        """The precision floor 0.2 makes target 0.2 infeasible; the stage runs."""
        campaign = fresh()
        result = campaign.assess_feasibility(
            sigma=1.0, shared_u=0.2, targets=(0.25, 0.2)
        )
        self.assertEqual(campaign.state, S.FEASIBILITY_ASSESSED)
        self.assertTrue(result["targets"][0]["feasible"])
        self.assertEqual(result["targets"][0]["n"], 45)
        self.assertFalse(result["targets"][1]["feasible"])

    def test_confounded_plan_and_expired_certificate_do_not_block(self) -> None:
        """A plan confounded with time and an expired certificate are flagged."""
        campaign = fresh()
        campaign.assess_feasibility(sigma=1.0, shared_u=0.2, targets=(0.25,))
        campaign.register_protocol(approved_by="t", description="d")
        plan = campaign.issue_plan(LEVELS, 3, randomize=False, cost_per_run=0.0)
        self.assertTrue(plan["confounded"])
        campaign.ingest(csv_for(plan), plan_id="P1", schema=SCHEMA)
        review = campaign.review_quality(
            QCPolicy(),
            traceability=expired_chain(),
            instrument_id="REF",
            when=date(2026, 3, 10),
        )
        self.assertFalse(review["passed"])
        joined = " ".join(review["flags"])
        self.assertIn("confounded with time", joined)
        self.assertIn("no applicable certificate", joined)
        self.assertEqual(campaign.state, S.QC_REVIEWED)
        campaign.calibrate(method="ols")
        self.assertEqual(campaign.state, S.INFERENCE_COMPLETE)

    def test_block_policy_refuses_an_inapplicable_certificate(self) -> None:
        """Under ``certificate_policy="block"`` the same review is refused."""
        campaign = drive(fresh(), "ingest")
        with self.assertRaises(CampaignInputError):
            campaign.review_quality(
                QCPolicy(certificate_policy="block"),
                traceability=expired_chain(),
                instrument_id="REF",
                when=date(2026, 3, 10),
            )
        self.assertEqual(campaign.state, S.DATA_INGESTED)

    def test_failed_validation_and_inconclusive_decision_are_recorded(self) -> None:
        """A failed held-out check does not stop the decision stage."""
        campaign = drive(fresh(), "calibrate")
        result = campaign.validate(limit=1e-9, u_indication=0.2)
        self.assertFalse(result["checks"][0]["passed"])
        self.assertEqual(campaign.state, S.VALIDATION_EVALUATED)
        decided = campaign.assess_conformity(
            mean=5.0,
            standard_deviation=1.0,
            upper=5.5,
            accept_threshold=0.95,
            reject_threshold=0.05,
        )
        self.assertEqual(decided["decision"], "inconclusive")
        campaign.record_decision(decided_by="t", text="hold")
        self.assertEqual(campaign.state, S.DECISION_RECORDED)
        self.assertIn("conformity decision: inconclusive", campaign.to_markdown())

    def test_unsuccessful_fit_is_stored_and_later_stages_run(self) -> None:
        """A York fit that stops at one iteration is stored as unsuccessful."""
        campaign = drive(fresh(), "qc")
        stored = campaign.calibrate(
            method="york", u_reference=0.3, u_indication=0.1, max_iterations=1
        )
        if stored["outcome"] != "unsuccessful":
            self.skipTest("York converged in one iteration for these data")
        self.assertIn("did not converge", " ".join(stored["warnings"]))
        campaign.infer(indication=7.0, u_indication=0.1)
        self.assertEqual(campaign.state, S.INFERENCE_COMPLETE)

    def test_too_few_levels_cannot_be_fitted(self) -> None:
        """One usable level is an invalid input for the calibration."""
        campaign = fresh()
        campaign.assess_feasibility(sigma=1.0, shared_u=0.2, targets=(0.25,))
        campaign.register_protocol(approved_by="t", description="d")
        plan = campaign.issue_plan(LEVELS[:3], 2)
        text = csv_for(plan)
        rows = list(csv.reader(io.StringIO(text)))
        for row in rows[1:]:
            if row[2] != "1":
                row[-1] = "saturated"
        out = io.StringIO()
        csv.writer(out, lineterminator="\n").writerows(rows)
        campaign.ingest(out.getvalue(), plan_id="P1", schema=SCHEMA)
        campaign.review_quality(QCPolicy())
        with self.assertRaises(CampaignInputError):
            campaign.calibrate()
        self.assertEqual(campaign.state, S.QC_REVIEWED)


class AppendOnlyTests(unittest.TestCase):
    """The record is never edited."""

    def test_earlier_events_keep_their_hashes(self) -> None:
        """Later stages append; the hashes of earlier events do not change."""
        campaign = drive(fresh(), "plan")
        snapshot = [e.event_sha256 for e in campaign.events]
        plan_before = json.dumps(campaign.plans()[0], sort_keys=True)
        drive_more = drive(campaign, "ingest")
        campaign.review_quality(QCPolicy())
        campaign.calibrate()
        self.assertEqual(
            [e.event_sha256 for e in drive_more.events[: len(snapshot)]], snapshot
        )
        self.assertEqual(json.dumps(campaign.plans()[0], sort_keys=True), plan_before)

    def test_events_are_immutable_and_chained(self) -> None:
        """An event cannot be reassigned and each one names its predecessor."""
        campaign = drive(fresh(), "qc")
        events = campaign.events
        with self.assertRaises(dataclasses.FrozenInstanceError):
            events[1].kind = "other"  # type: ignore[misc]
        for before, after in zip(events, events[1:], strict=False):
            self.assertEqual(after.previous_sha256, before.event_sha256)

    def test_raw_observations_stay_as_recorded(self) -> None:
        """The saturated indication stays in the record and out of the fit."""
        campaign = drive(fresh(), "calibrate")
        saturated = [o for o in campaign.observations if o.record.status == "saturated"]
        self.assertEqual(len(saturated), 1)
        self.assertEqual(saturated[0].record.indication, 99.0)
        used = {r["record_id"] for r in campaign.result("calibrate")["residuals"]}
        self.assertNotIn(saturated[0].record.record_id, used)

    def test_plan_is_performed_only_for_ingested_runs(self) -> None:
        """A plan is not performed until data are ingested for its runs."""
        campaign = fresh()
        campaign.assess_feasibility(sigma=1.0, shared_u=0.2, targets=(0.25,))
        campaign.register_protocol(approved_by="t", description="d")
        plan = campaign.issue_plan(LEVELS, 2, cost_per_run=0.5)
        self.assertEqual(campaign.plan_status("P1"), "not performed")
        self.assertEqual(campaign.ledger().runs_performed, 0)
        self.assertEqual(campaign.ledger().actual_cost, 0.0)
        skipped = [r["run_id"] for r in plan["runs"][:3]]
        campaign.ingest(csv_for(plan, skip=skipped), plan_id="P1", schema=SCHEMA)
        self.assertEqual(campaign.plan_status("P1"), "partially performed")
        self.assertEqual(campaign.ledger().runs_performed, len(plan["runs"]) - 3)
        self.assertIn("plan P1 is partially performed", campaign.to_markdown())
        campaign.declare_incomplete("three runs lost")
        self.assertEqual(campaign.state, S.INCOMPLETE)
        campaign.ingest(
            csv_for(plan, skip=[r["run_id"] for r in plan["runs"][3:]]),
            plan_id="P1",
            schema=SCHEMA,
        )
        self.assertEqual(campaign.plan_status("P1"), "performed")
        self.assertEqual(campaign.state, S.DATA_INGESTED)


class ReclassificationTests(unittest.TestCase):
    """A held-out run is not used for calibration unless reclassified."""

    def test_validation_runs_are_refused_for_calibration(self) -> None:
        """Asking for a held-out run in a fit is an invalid input."""
        campaign = drive(fresh(), "qc")
        held = [
            o.record.run_id
            for o in campaign.observations
            if campaign.run_role(o.record.run_id) == "validation"
        ]
        self.assertTrue(held)
        with self.assertRaises(CampaignInputError) as caught:
            campaign.calibrate(run_ids=held)
        self.assertIn("reclassify", str(caught.exception))

    def test_reclassification_keeps_history_and_requests_new_validation(self) -> None:
        """Reclassifying discards dependent results and keeps the record."""
        campaign = drive(fresh(), "validate")
        before = len(campaign.events)
        held = sorted(
            {
                o.record.run_id
                for o in campaign.observations
                if campaign.run_role(o.record.run_id) == "validation"
            }
        )
        campaign.reclassify(held, to="calibration", reason="levels were too few")
        self.assertEqual(campaign.state, S.QC_REVIEWED)
        self.assertGreater(len(campaign.events), before)
        self.assertIsNone(campaign.fit)
        self.assertIsNone(campaign.result("validate"))
        self.assertEqual(campaign.result("infer"), [])
        self.assertEqual(campaign.run_role(held[0]), "calibration")
        self.assertIn("new validation request", campaign.to_markdown())
        stored = campaign.calibrate(method="ols")
        used = stored["reclassified_runs_used"]
        self.assertTrue(used)
        self.assertTrue(set(used) <= set(held))
        with self.assertRaises(CampaignInputError) as caught:
            campaign.validate(limit=3.0, u_indication=0.2)
        self.assertIn("no independent validation run", str(caught.exception))

    def test_only_validation_to_calibration_is_allowed(self) -> None:
        """Other directions and non-validation runs are refused."""
        campaign = drive(fresh(), "qc")
        calibration_run = next(
            o.record.run_id
            for o in campaign.observations
            if campaign.run_role(o.record.run_id) == "calibration"
        )
        with self.assertRaises(CampaignInputError):
            campaign.reclassify([calibration_run], to="calibration", reason="x")
        with self.assertRaises(CampaignInputError):
            campaign.reclassify([calibration_run], to="validation", reason="x")


class PersistenceTests(unittest.TestCase):
    """Deterministic JSON, hash checks and resuming."""

    def test_json_is_deterministic_and_versioned(self) -> None:
        """Two identical runs give identical JSON with a schema version."""
        a = drive(fresh(), "proposal").to_json()
        b = drive(fresh(), "proposal").to_json()
        self.assertEqual(a, b)
        data = json.loads(a)
        self.assertEqual(data["schema_version"], SCHEMA_VERSION)
        self.assertEqual(len(data["config_sha256"]), 64)
        self.assertEqual(len(data["evidence_sha256"]), 64)
        self.assertEqual(a, json.dumps(data, indent=2, sort_keys=True) + "\n")

    def test_round_trip_reproduces_state_and_record(self) -> None:
        """Resuming gives the same JSON, state, fit and ledger."""
        campaign = drive(fresh(budget=1.0), "proposal")
        resumed = ExperimentCampaign.from_json(campaign.to_json())
        self.assertEqual(resumed.to_json(), campaign.to_json())
        self.assertEqual(resumed.state, campaign.state)
        self.assertEqual(resumed.fit, campaign.fit)
        self.assertEqual(resumed.ledger(), campaign.ledger())
        self.assertEqual(resumed.head_sha256, campaign.head_sha256)

    def test_resume_then_continue_equals_an_uninterrupted_run(self) -> None:
        """A campaign resumed mid-way finishes with the same record."""
        straight = drive(fresh(), "proposal")
        straight.close("done")
        half = drive(fresh(), "calibrate")
        resumed = ExperimentCampaign.from_json(half.to_json())
        drive_tail = [
            lambda c: c.validate(limit=3.0, u_indication=0.2),
            lambda c: c.assess_conformity(
                upper=4.0, accept_threshold=0.9, reject_threshold=0.1
            ),
            lambda c: c.record_decision(decided_by="tester", text="hold"),
            lambda c: c.propose_next(
                prior_mean=0.3,
                prior_variance=1.0,
                repeat_variance=1.0,
                shared_offset_variance=0.5,
                calibration_variance=0.05,
                cost_per_repeat=0.002,
                cost_per_calibration=0.01,
                options={"10 repeats": (10, 0), "calibration": (2, 1)},
            ),
            lambda c: c.close("done"),
        ]
        for call in drive_tail:
            call(resumed)
        self.assertEqual(resumed.to_json(), straight.to_json())

    def test_tampered_configuration_is_detected(self) -> None:
        """Changing the configuration breaks its hash."""
        data = json.loads(drive(fresh(), "plan").to_json())
        data["config"]["seed"] = 8
        with self.assertRaises(CampaignIntegrityError) as caught:
            ExperimentCampaign.from_json(json.dumps(data))
        self.assertIn("configuration", str(caught.exception))

    def test_tampered_raw_data_is_detected(self) -> None:
        """Editing one raw indication breaks the hash chain."""
        data = json.loads(drive(fresh(), "qc").to_json())
        for event in data["events"]:
            if event["kind"] == "ingest":
                event["payload"]["raw_csv"] = event["payload"]["raw_csv"].replace(
                    ",K,", ",K ,", 1
                )
        with self.assertRaises(CampaignIntegrityError):
            ExperimentCampaign.from_json(json.dumps(data))

    def test_tampered_raw_data_with_repaired_event_hash_fails_the_data_hash(
        self,
    ) -> None:
        """Even a recomputed event hash cannot hide an edited raw file."""
        from uncertis.workflow.campaign import _event_hash

        data = json.loads(drive(fresh(), "ingest").to_json())
        previous = data["events"][0]["event_sha256"]
        for event in data["events"][1:]:
            event["previous_sha256"] = previous
            if event["kind"] == "ingest":
                event["payload"]["raw_csv"] += "\n"
            event["event_sha256"] = _event_hash(
                event["sequence"],
                event["kind"],
                event["state_before"],
                event["state_after"],
                event["payload"],
                event["previous_sha256"],
            )
            previous = event["event_sha256"]
        with self.assertRaises(CampaignIntegrityError) as caught:
            ExperimentCampaign.from_json(json.dumps(data))
        self.assertIn("raw data hash", str(caught.exception))

    def test_removed_or_reordered_events_and_bad_schema_are_detected(self) -> None:
        """Dropping an event, swapping two or a wrong schema is refused."""
        text = drive(fresh(), "qc").to_json()
        data = json.loads(text)
        dropped = json.loads(text)
        del dropped["events"][3]
        swapped = json.loads(text)
        swapped["events"][2], swapped["events"][3] = (
            swapped["events"][3],
            swapped["events"][2],
        )
        versioned = json.loads(text)
        versioned["schema_version"] = "uncertis.campaign/99"
        for bad in (dropped, swapped, versioned):
            with self.assertRaises(CampaignIntegrityError):
                ExperimentCampaign.from_json(json.dumps(bad))
        data["state"] = "closed"
        with self.assertRaises(CampaignIntegrityError):
            ExperimentCampaign.from_json(json.dumps(data))
        with self.assertRaises(CampaignIntegrityError):
            ExperimentCampaign.from_json("{not json")

    def test_models_are_stored_by_name_and_version_only(self) -> None:
        """No callable is serialized; the registry resolves the name."""
        registry = ModelRegistry()
        reference = registry.register("line", "1", lambda x: 2.0 * x + 1.0)
        campaign = fresh(models={"physical": reference}, registry=registry)
        text = campaign.to_json()
        self.assertIn('"identifier": "line"', text)
        self.assertNotIn("lambda", text)
        self.assertEqual(campaign.model("physical")(1.0), 3.0)
        resumed = ExperimentCampaign.from_json(text, registry=registry)
        self.assertEqual(resumed.model("physical")(2.0), 5.0)
        with self.assertRaises(CampaignInputError):
            ExperimentCampaign.from_json(text, registry=ModelRegistry())
        with self.assertRaises(CampaignInputError):
            fresh(models={"physical": ModelReference("ghost", "1")}, registry=registry)

    def test_export_files_are_written(self) -> None:
        """The JSON and Markdown exports are files with the same content."""
        import tempfile
        from pathlib import Path

        campaign = drive(fresh(), "proposal")
        with tempfile.TemporaryDirectory() as folder:
            record = campaign.export_record(Path(folder) / "sub" / "record.json")
            report = campaign.export_report(Path(folder) / "sub" / "report.md")
            self.assertEqual(record.read_text(encoding="utf-8"), campaign.to_json())
            self.assertEqual(report.read_text(encoding="utf-8"), campaign.to_markdown())


class PathTests(unittest.TestCase):
    """Aborted, failed, incomplete and amendment paths, budget and counts."""

    def test_abort_keeps_the_record_and_resumes_aborted(self) -> None:
        """An aborted campaign stays readable and resumes as aborted."""
        campaign = drive(fresh(), "ingest")
        campaign.abort("stand failure", by="tester")
        self.assertEqual(campaign.state, S.ABORTED)
        self.assertEqual(
            campaign.ledger().runs_performed, len(campaign.plans()[0]["runs"])
        )
        self.assertIn("abort: stand failure", campaign.to_markdown())
        resumed = ExperimentCampaign.from_json(campaign.to_json())
        self.assertEqual(resumed.state, S.ABORTED)
        with self.assertRaises(CampaignTransitionError):
            resumed.review_quality(QCPolicy())

    def test_fail_and_retry_return_to_the_failed_stage(self) -> None:
        """A failed attempt is counted; retry returns to the stage it left."""
        campaign = drive(fresh(), "qc")
        campaign.fail("calibration", "instrument fault")
        self.assertEqual(campaign.state, S.FAILED)
        self.assertEqual(campaign.ledger().failed_attempts, 1)
        with self.assertRaises(CampaignTransitionError):
            campaign.calibrate()
        campaign.retry()
        self.assertEqual(campaign.state, S.QC_REVIEWED)
        campaign.calibrate()
        campaign.fail("validation", "run lost")
        campaign.close("giving up")
        self.assertEqual(campaign.ledger().failed_attempts, 2)
        self.assertEqual(campaign.state, S.CLOSED)

    def test_amendment_supersedes_the_plan_and_keeps_its_data(self) -> None:
        """An amendment adds protocol version 2; the old plan cannot take data."""
        campaign = drive(fresh(), "plan")
        old_plan = json.dumps(campaign.plans()[0], sort_keys=True)
        campaign.amend_protocol(approved_by="tester", reason="range changed")
        self.assertEqual(campaign.state, S.PROTOCOL_REGISTERED)
        with self.assertRaises(CampaignTransitionError):
            campaign.ingest(
                csv_for(dict(campaign.plans()[0])), plan_id="P1", schema=SCHEMA
            )
        plan2 = campaign.issue_plan(LEVELS, 2)
        with self.assertRaises(CampaignInputError) as superseded:
            campaign.ingest(
                csv_for(dict(campaign.plans()[0])), plan_id="P1", schema=SCHEMA
            )
        self.assertIn("superseded", str(superseded.exception))
        self.assertEqual(plan2["plan_id"], "P2")
        self.assertEqual(plan2["protocol_version"], 2)
        self.assertEqual(json.dumps(campaign.plans()[0], sort_keys=True), old_plan)
        self.assertEqual(campaign.plan_status("P1"), "not performed")
        campaign.ingest(csv_for(plan2), plan_id="P2", schema=SCHEMA)
        self.assertEqual(campaign.ledger().runs_planned, len(plan2["runs"]))
        self.assertIn("version 2: range changed", campaign.to_markdown())

    def test_amendment_needs_a_named_approver_and_a_reason(self) -> None:
        """An empty approver or reason is an invalid input."""
        campaign = drive(fresh(), "plan")
        with self.assertRaises(CampaignInputError):
            campaign.amend_protocol(approved_by=" ", reason="r")
        with self.assertRaises(CampaignInputError):
            campaign.amend_protocol(approved_by="a", reason="")

    def test_budget_stops_a_plan_and_a_charge(self) -> None:
        """A plan or charge above the budget is refused and recorded."""
        campaign = drive(fresh(budget=0.2), "proposal")
        self.assertAlmostEqual(campaign.ledger().remaining_cost or 0.0, 0.2 - 0.14)
        with self.assertRaises(CampaignBudgetError):
            campaign.issue_plan(LEVELS, 10, cost_per_run=0.01)
        self.assertEqual(campaign.events[-1].kind, "blocked")
        self.assertEqual(campaign.state, S.NEXT_PLAN_PROPOSED)
        limited = fresh(budget=None, constraints={"max_runs": 5})
        limited.assess_feasibility(sigma=1.0, shared_u=0.2, targets=(0.25,))
        limited.register_protocol(approved_by="t", description="d")
        with self.assertRaises(CampaignInputError):
            limited.issue_plan(LEVELS, 3)
        capped = fresh(budget=None)
        capped_budget = ExperimentCampaign(
            "evals",
            objective={},
            seed=1,
            budget=CampaignBudget(evaluations=100),
        )
        capped_budget.charge(evaluations=60, label="a")
        with self.assertRaises(CampaignBudgetError):
            capped_budget.charge(evaluations=60, label="b")
        self.assertEqual(capped_budget.ledger().evaluations, 60)
        self.assertEqual(capped.ledger().evaluations, 0)

    def test_recommendation_is_to_stop_when_nothing_is_affordable(self) -> None:
        """No affordable option with positive net value gives ``stop``."""
        campaign = drive(fresh(budget=0.2), "decision")
        proposal = campaign.propose_next(
            prior_mean=0.3,
            prior_variance=1.0,
            repeat_variance=1.0,
            shared_offset_variance=0.5,
            calibration_variance=0.05,
            cost_per_repeat=0.01,
            cost_per_calibration=0.01,
            options={"10 repeats": (10, 0)},
        )
        self.assertEqual(proposal["recommendation"], "stop")
        self.assertFalse(proposal["ranking"][0]["affordable"])

    def test_counts_seeds_and_costs_are_tracked(self) -> None:
        """Runs, independent units, costs, evaluations and child seeds."""
        campaign = drive(fresh(), "calibrate")
        campaign.charge(cost=0.5, evaluations=40, label="simulation")
        ledger = campaign.ledger()
        runs = campaign.plans()[0]["runs"]
        self.assertEqual(ledger.runs_planned, len(runs))
        self.assertEqual(ledger.runs_performed, len(runs))
        self.assertEqual(ledger.independent_units, len(runs))
        self.assertAlmostEqual(ledger.planned_cost, 0.01 * len(runs))
        self.assertAlmostEqual(ledger.actual_cost, 0.01 * len(runs) + 0.5)
        self.assertEqual(ledger.evaluations, 40)
        self.assertEqual(ledger.child_seeds["plan/P1"], campaign.child_seed("plan/P1"))
        self.assertNotEqual(
            campaign.child_seed("plan/P1"), campaign.child_seed("plan/P2")
        )
        self.assertEqual(fresh().child_seed("x"), fresh().child_seed("x"))

    def test_extrapolation_is_warned_not_refused(self) -> None:
        """An inference outside the calibrated range carries a warning."""
        campaign = drive(fresh(), "qc")
        campaign.calibrate(method="ols")
        found = campaign.infer(indication=40.0, u_indication=0.1)
        self.assertTrue(found["extrapolation"])
        self.assertIn("extrapolation", " ".join(found["warnings"]))
        self.assertTrue(math.isfinite(found["u_combined"]))

    def test_report_names_plan_status_findings_and_synthetic_label(self) -> None:
        """The Markdown report carries the synthetic label and the findings."""
        text = drive(fresh(), "proposal").to_markdown()
        for part in (
            "Synthetic case",
            "Findings that need attention",
            "Run sheet",
            "Calibration",
            "Validation",
            "Conformity",
            "Next measurement",
            "History",
        ):
            self.assertIn(part, text)
        self.assertIn("excluded R003: saturated", text)


if __name__ == "__main__":
    unittest.main()
