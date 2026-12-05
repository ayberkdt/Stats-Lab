"""Tests of the measurement-study and experimental-study entry points.

Both classes are facades over ``ExperimentCampaign``. The tests run each one
through its stages on synthetic bench data, check that the record is the
campaign's own record (same events, same hash chain), that the JSON round
trip resumes and refuses a tampered record, and that the two entry points
differ exactly where the module says they do: the measurement study has no
design stage and issues its runs in the stated order, the experimental study
checks a design and then issues it randomized.

Every number is synthetic. The expected values are recomputed in the test
from the data-generating line, never taken from the implementation.

References:
    [REF-JCGM-100-2008], [REF-MONTGOMERY-2017], [REF-UNCERTIS-REPORTING].

"""

from __future__ import annotations

import csv
import io
import json
import random
import tempfile
import unittest
from pathlib import Path
from typing import Any

from uncertis.workflow import (
    CampaignBudget,
    CampaignBudgetError,
    CampaignInputError,
    CampaignIntegrityError,
    CampaignState,
    CampaignTransitionError,
    ExperimentalDesign,
    ExperimentalStudy,
    ExperimentCampaign,
    MeasurementStudy,
    QCPolicy,
)

SCHEMA = ("record_id", "run_id", "reference", "indication", "unit")
GAIN = 1.5
OFFSET = 0.25
NOISE = 0.05
OBJECTIVE = {"measurand": "bench displacement", "target_u": 0.05}


def synthetic_csv(plan: dict[str, Any], seed: int) -> str:
    """Return raw CSV text for a plan from the line ``y = 0.25 + 1.5 x``.

    Args:
        plan: A plan record.
        seed: Seed of the noise.

    Returns:
        CSV text with the five required columns.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated beyond the
        line of the module docstring.

    """
    rng = random.Random(seed)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(SCHEMA)
    for run in plan["runs"]:
        value = OFFSET + GAIN * run["level"] + rng.gauss(0.0, NOISE)
        writer.writerow(
            [
                f"R-{run['position']:03d}",
                run["run_id"],
                run["level"],
                f"{value:.6f}",
                "mm",
            ]
        )
    return out.getvalue()


def run_measurement_study() -> MeasurementStudy:
    """Run a measurement study through validation and a decision.

    Returns:
        The study after ``assess_conformity``.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """
    study = MeasurementStudy(
        "bench-displacement",
        objective=OBJECTIVE,
        seed=11,
        unit="mm",
        reference_unit="mm",
        synthetic=True,
    )
    study.assess_feasibility(sigma=NOISE, shared_u=0.01, targets=(0.05,))
    study.register_protocol(approved_by="test-approver", description="fixed levels")
    plan = study.sequence(
        (1.0, 2.0, 3.0, 4.0), 3, validation_levels=(2.5,), validation_replicates=3
    )
    study.ingest(synthetic_csv(plan, 5), plan_id="P1", schema=SCHEMA)
    study.review_quality(QCPolicy())
    study.calibrate(method="ols")
    study.infer(indication=4.0, u_indication=NOISE)
    study.validate(limit=3.0, u_indication=NOISE)
    study.assess_conformity(upper=3.5, accept_threshold=0.95, reject_threshold=0.05)
    study.record_decision(decided_by="test-approver", text="decision recorded")
    return study


def run_experimental_study() -> ExperimentalStudy:
    """Run a designed experiment from design to a decision.

    Returns:
        The study after ``assess_conformity``.

    References:
        [REF-MONTGOMERY-2017]. No mathematical equation is evaluated.

    """
    study = ExperimentalStudy(
        "bench-displacement-designed",
        objective=OBJECTIVE,
        seed=11,
        budget=CampaignBudget(cost=10.0),
        constraints={"reference_range": (0.0, 5.0), "max_runs": 20},
        unit="mm",
        reference_unit="mm",
        synthetic=True,
    )
    study.assess_feasibility(sigma=NOISE, shared_u=0.01, targets=(0.05,))
    study.register_protocol(approved_by="test-approver", description="designed")
    design = study.design(
        (1.0, 2.0, 3.0, 4.0),
        3,
        validation_levels=(2.5,),
        validation_replicates=3,
        cost_per_run=0.1,
    )
    plan = study.randomize(design, label="randomized levels")
    study.ingest(synthetic_csv(plan, 6), plan_id="P1", schema=SCHEMA)
    study.review_quality(QCPolicy())
    study.calibrate(method="ols")
    study.infer(indication=4.0, u_indication=NOISE)
    study.validate(limit=3.0, u_indication=NOISE)
    study.assess_conformity(upper=3.5, accept_threshold=0.95, reject_threshold=0.05)
    study.record_decision(decided_by="test-approver", text="decision recorded")
    return study


class MeasurementStudyTests(unittest.TestCase):
    """The measurement study has no design stage and keeps the stated order."""

    @classmethod
    def setUpClass(cls) -> None:
        """Run the study once."""
        cls.study = run_measurement_study()

    def test_run_through_reaches_a_decision_with_the_fit_recovered(self) -> None:
        """The OLS line recovers the data-generating gain and offset."""
        campaign = self.study.campaign
        self.assertEqual(self.study.state, CampaignState.DECISION_RECORDED)
        fit = campaign.fit
        assert fit is not None
        self.assertAlmostEqual(fit.slope, GAIN, delta=4.0 * NOISE / 0.7)
        self.assertAlmostEqual(fit.intercept, OFFSET, delta=4.0 * NOISE / 0.5)

    def test_runs_are_in_the_stated_order_and_not_randomized(self) -> None:
        """The plan lists each level in turn and says it was not randomized."""
        plan = self.study.campaign.plans()[0]
        self.assertFalse(plan["randomized"])
        levels = [r["level"] for r in plan["runs"]]
        expected = [v for v in (1.0, 2.0, 3.0, 4.0, 2.5) for _ in range(3)]
        self.assertEqual(levels, expected)
        self.assertIn("not randomized", plan["summary"])

    def test_has_no_design_stage(self) -> None:
        """The measurement study exposes ``sequence`` and no design stage."""
        self.assertFalse(hasattr(self.study, "design"))
        self.assertFalse(hasattr(self.study, "randomize"))

    def test_json_round_trip_resumes_to_the_same_record(self) -> None:
        """A saved study resumes with the same hash chain and state."""
        text = self.study.to_json()
        resumed = MeasurementStudy.from_json(text)
        self.assertIsInstance(resumed, MeasurementStudy)
        self.assertEqual(resumed.to_json(), text)
        self.assertEqual(resumed.campaign.head_sha256, self.study.campaign.head_sha256)
        self.assertEqual(resumed.state, self.study.state)

    def test_record_is_the_campaign_record(self) -> None:
        """The study record loads as a plain campaign with the same events."""
        campaign = ExperimentCampaign.from_json(self.study.to_json())
        self.assertEqual(campaign.to_json(), self.study.campaign.to_json())

    def test_tampered_record_is_refused(self) -> None:
        """Changing one stored number breaks the hash chain."""
        data = json.loads(self.study.to_json())
        data["config"]["seed"] = 12
        with self.assertRaises(CampaignIntegrityError):
            MeasurementStudy.from_json(json.dumps(data))

    def test_stage_out_of_order_is_refused(self) -> None:
        """A study in the draft state cannot calibrate."""
        study = MeasurementStudy("draft", objective=OBJECTIVE, seed=1)
        with self.assertRaises(CampaignTransitionError):
            study.calibrate(method="ols")

    def test_report_and_exports(self) -> None:
        """The Markdown report and both exports are written."""
        text = self.study.to_markdown()
        self.assertIn("bench-displacement", text)
        with tempfile.TemporaryDirectory() as folder:
            record = self.study.export_record(Path(folder) / "a" / "record.json")
            report = self.study.export_report(Path(folder) / "a" / "report.md")
            self.assertEqual(record.read_text(encoding="utf-8"), self.study.to_json())
            self.assertEqual(report.read_text(encoding="utf-8"), text)

    def test_close_ends_the_study(self) -> None:
        """A decision is recorded and the study is closed."""
        study = MeasurementStudy.from_json(self.study.to_json())
        study.close("finished")
        self.assertEqual(study.state, CampaignState.CLOSED)


class ExperimentalStudyTests(unittest.TestCase):
    """The experimental study checks a design, then issues it randomized."""

    @classmethod
    def setUpClass(cls) -> None:
        """Run the study once."""
        cls.study = run_experimental_study()

    def test_run_through_reaches_a_decision(self) -> None:
        """The designed experiment recovers the line and reaches a decision."""
        self.assertEqual(self.study.state, CampaignState.DECISION_RECORDED)
        fit = self.study.campaign.fit
        assert fit is not None
        self.assertAlmostEqual(fit.slope, GAIN, delta=4.0 * NOISE / 0.7)

    def test_design_counts_runs_and_cost(self) -> None:
        """Twelve calibration runs plus three held-out runs at 0.1 each."""
        study = ExperimentalStudy(
            "d",
            objective=OBJECTIVE,
            seed=3,
            budget=CampaignBudget(cost=10.0),
        )
        design = study.design(
            (1.0, 2.0, 3.0, 4.0),
            3,
            validation_levels=(2.5,),
            validation_replicates=3,
            cost_per_run=0.1,
        )
        self.assertIsInstance(design, ExperimentalDesign)
        self.assertEqual(design.runs, 4 * 3 + 3)
        self.assertAlmostEqual(design.planned_cost, 1.5, places=12)
        self.assertAlmostEqual(design.remaining_cost or 0.0, 10.0, places=12)
        self.assertEqual(study.state, CampaignState.DRAFT)

    def test_design_is_not_recorded_until_randomized(self) -> None:
        """Checking a design appends no event; issuing it appends one plan."""
        study = ExperimentalStudy("d", objective=OBJECTIVE, seed=3)
        study.assess_feasibility(sigma=NOISE, shared_u=0.01, targets=(0.05,))
        study.register_protocol(approved_by="a", description="d")
        before = len(study.campaign.events)
        design = study.design((1.0, 2.0, 3.0), 2)
        self.assertEqual(len(study.campaign.events), before)
        plan = study.randomize(design)
        self.assertEqual(len(study.campaign.events), before + 1)
        self.assertTrue(plan["randomized"])
        self.assertIn("design: 6 runs", plan["label"])

    def test_randomized_plan_uses_the_child_seed_of_the_plan(self) -> None:
        """The plan seed is the campaign child seed of ``plan/P1``."""
        plan = self.study.campaign.plans()[0]
        self.assertEqual(plan["seed"], self.study.campaign.child_seed("plan/P1"))

    def test_design_refuses_invalid_levels(self) -> None:
        """Repeated levels, an out-of-range level and too many runs."""
        study = ExperimentalStudy(
            "d",
            objective=OBJECTIVE,
            seed=3,
            constraints={"reference_range": (0.0, 5.0), "max_runs": 8},
        )
        with self.assertRaises(CampaignInputError):
            study.design((1.0, 1.0), 2)
        with self.assertRaises(CampaignInputError):
            study.design((1.0, 9.0), 2)
        with self.assertRaises(CampaignInputError):
            study.design((1.0, 2.0, 3.0), 3)

    def test_design_refuses_a_plan_above_the_budget(self) -> None:
        """A planned cost above the budget is a budget error."""
        study = ExperimentalStudy(
            "d", objective=OBJECTIVE, seed=3, budget=CampaignBudget(cost=1.0)
        )
        with self.assertRaises(CampaignBudgetError):
            study.design((1.0, 2.0), 5, cost_per_run=0.2)

    def test_json_round_trip_resumes_and_continues(self) -> None:
        """A resumed study has the same record and can take the next stage."""
        text = self.study.to_json()
        resumed = ExperimentalStudy.from_json(text)
        self.assertIsInstance(resumed, ExperimentalStudy)
        self.assertEqual(resumed.to_json(), text)
        resumed.close("finished after resuming")
        self.assertEqual(resumed.state, CampaignState.CLOSED)
        self.assertEqual(
            len(resumed.campaign.events), len(self.study.campaign.events) + 1
        )

    def test_two_entry_points_issue_different_orders_from_one_seed(self) -> None:
        """The randomized order differs from the standard order of the same runs."""
        ordered = run_measurement_study().campaign.plans()[0]
        random_plan = self.study.campaign.plans()[0]
        self.assertTrue(random_plan["randomized"])
        self.assertFalse(ordered["randomized"])
        self.assertNotEqual(
            [r["level"] for r in random_plan["runs"]],
            sorted(r["level"] for r in random_plan["runs"]),
        )


if __name__ == "__main__":
    unittest.main()
