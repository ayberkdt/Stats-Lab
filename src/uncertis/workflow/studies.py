"""Entry points for a measurement study and a designed experiment.

Both classes are thin facades over :class:`~uncertis.workflow.campaign.
ExperimentCampaign`. They add no state of their own to the record, no
formula and no new stage logic: every call is one campaign stage, appends the
same hash-chained event, and a study saved with :meth:`to_json` is a campaign
record that :meth:`from_json` resumes (or refuses) with the campaign's own
integrity checks.

What differs is which stages a reader sees:

- :class:`MeasurementStudy` is a pure measurement study. The levels to
  measure are given and are measured in the stated order; there is no design
  stage and no randomization claim. The stages are feasibility, protocol,
  :meth:`MeasurementStudy.sequence`, data, quality review, calibration,
  inference, validation, a conformity decision and the report.
- :class:`ExperimentalStudy` is a designed experiment. Its plan has two stages
  before data exist: :meth:`ExperimentalStudy.design` checks a candidate
  design against the approved constraints and the budget, and
  :meth:`ExperimentalStudy.randomize` issues it with a randomized run order
  (the child seed of the plan). Everything after the plan is the same as in
  a measurement study.

Rules inherited from the campaign: records are append-only, an unfavourable
result is recorded rather than refused, held-out runs are not used for
calibration without an explicit reclassification, and a plan is reported as
performed only for the runs whose data were ingested.

Main entry points:
    ``MeasurementStudy``: a measurement study without a design stage.
    ``ExperimentalStudy``: a designed experiment with design and
        randomization stages.
    ``ExperimentalDesign``: a candidate design checked by ``design``.

References:
    [REF-JCGM-100-2008], [REF-MONTGOMERY-2017], [REF-UNCERTIS-REPORTING].

"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.workflow.campaign import (
    CampaignBudget,
    CampaignBudgetError,
    CampaignInputError,
    CampaignState,
    ExperimentCampaign,
    ModelReference,
    ModelRegistry,
)


@dataclass(frozen=True)
class ExperimentalDesign:
    """A candidate design that passed the checks of ``design``.

    Attributes:
        levels: Calibration reference levels.
        replicates: Replicates per calibration level.
        validation_levels: Held-out reference levels.
        validation_replicates: Replicates per held-out level.
        cost_per_run: Planned cost of one run.
        runs: Number of runs the design will issue.
        planned_cost: ``cost_per_run * runs``.
        remaining_cost: Budget left when the design was checked (``None``
            when no cost limit was declared).

    References:
        [REF-MONTGOMERY-2017]. No mathematical equation is evaluated.

    """

    levels: tuple[float, ...]
    replicates: int
    validation_levels: tuple[float, ...]
    validation_replicates: int
    cost_per_run: float
    runs: int
    planned_cost: float
    remaining_cost: float | None


class _StudyBase:
    """Shared delegation to the campaign stages that both studies expose.

    Args:
        campaign: The campaign that holds the record.

    References:
        [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

    """

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def __init__(self, campaign: ExperimentCampaign) -> None:
        """Wrap a campaign.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        self._campaign = campaign

    @property
    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def campaign(self) -> ExperimentCampaign:
        """Return the campaign that holds the record.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        return self._campaign

    @property
    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def state(self) -> CampaignState:
        """Return the current state of the record.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        return self._campaign.state

    @_equation("EQ-MEAS-PLAN-002")
    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def assess_feasibility(self, **kwargs: Any) -> dict[str, Any]:
        """Run :meth:`ExperimentCampaign.assess_feasibility`.

        Args:
            **kwargs: ``sigma``, ``shared_u`` and ``targets``.

        Returns:
            The stored feasibility result.

        References:
            [EQ-MEAS-PLAN-002], [REF-JCGM-100-2008].

        """
        return self._campaign.assess_feasibility(**kwargs)

    @_source("REF-MONTGOMERY-2017", where=None, relation="background")
    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def register_protocol(
        self, *, approved_by: str, description: str
    ) -> dict[str, Any]:
        """Run :meth:`ExperimentCampaign.register_protocol`.

        Args:
            approved_by: Name of the person who approved the protocol.
            description: What the protocol covers.

        Returns:
            The stored protocol record.

        References:
            [REF-MONTGOMERY-2017], [REF-UNCERTIS-REPORTING].

        """
        return self._campaign.register_protocol(
            approved_by=approved_by, description=description
        )

    @_source("REF-JCGM-200-2012", where=None, relation="background")
    def ingest(self, raw_csv: str, **kwargs: Any) -> dict[str, Any]:
        """Run :meth:`ExperimentCampaign.ingest`.

        Args:
            raw_csv: CSV text with the library's indication columns.
            **kwargs: ``plan_id``, ``schema`` and the optional arguments of
                the campaign method.

        Returns:
            The stored batch record.

        References:
            [REF-JCGM-200-2012]. No mathematical equation is evaluated.

        """
        return self._campaign.ingest(raw_csv, **kwargs)

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def review_quality(self, policy: Any, **kwargs: Any) -> dict[str, Any]:
        """Run :meth:`ExperimentCampaign.review_quality`.

        Args:
            policy: The quality policy declared before the review.
            **kwargs: Optional traceability, instrument and date.

        Returns:
            The stored review.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        return self._campaign.review_quality(policy, **kwargs)

    @_equation("EQ-MEAS-CAL-001")
    @_equation("EQ-MEAS-CAL-003")
    def calibrate(self, **kwargs: Any) -> dict[str, Any]:
        """Run :meth:`ExperimentCampaign.calibrate`.

        Args:
            **kwargs: Method, uncertainties and run selection.

        Returns:
            The stored calibration.

        References:
            [EQ-MEAS-CAL-001], [EQ-MEAS-CAL-003].

        """
        return self._campaign.calibrate(**kwargs)

    @_equation("EQ-MEAS-CAL-004")
    @_source(
        "REF-JCGM-100-2008",
        where="Section H.3.4",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived open-access copy (www.bipm.org). Earlier "
            "locator: Section 5.1.2."
        ),
    )
    def infer(self, **kwargs: Any) -> dict[str, Any]:
        """Run :meth:`ExperimentCampaign.infer`.

        Args:
            **kwargs: Indication, uncertainties and Monte Carlo draws.

        Returns:
            The stored inference.

        References:
            [EQ-MEAS-CAL-004], [REF-JCGM-100-2008].

        """
        return self._campaign.infer(**kwargs)

    @_equation("EQ-MEAS-HOLD-001")
    def validate(self, **kwargs: Any) -> dict[str, Any]:
        """Run :meth:`ExperimentCampaign.validate`.

        Args:
            **kwargs: Limit and uncertainties.

        Returns:
            The stored validation.

        References:
            [EQ-MEAS-HOLD-001].

        """
        return self._campaign.validate(**kwargs)

    @_equation("EQ-MEAS-CONF-001")
    @_source("REF-JCGM-106-2012", where=None, relation="background")
    def assess_conformity(self, **kwargs: Any) -> dict[str, Any]:
        """Run :meth:`ExperimentCampaign.assess_conformity`.

        Args:
            **kwargs: Tolerance limits and decision thresholds.

        Returns:
            The stored decision.

        References:
            [EQ-MEAS-CONF-001], [REF-JCGM-106-2012].

        """
        return self._campaign.assess_conformity(**kwargs)

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def record_decision(self, *, decided_by: str, text: str) -> dict[str, Any]:
        """Run :meth:`ExperimentCampaign.record_decision`.

        Args:
            decided_by: Name of the person who decided.
            text: The decision.

        Returns:
            The stored decision record.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        return self._campaign.record_decision(decided_by=decided_by, text=text)

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def close(self, reason: str) -> None:
        """Run :meth:`ExperimentCampaign.close`.

        Args:
            reason: Why the study ends.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        self._campaign.close(reason)

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def to_json(self) -> str:
        """Return the record as deterministic JSON.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        return self._campaign.to_json()

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def to_markdown(self) -> str:
        """Return the Markdown report of the record.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        return self._campaign.to_markdown()

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def export_record(self, path: str | Path) -> Path:
        """Write the JSON record to a file.

        Args:
            path: Destination.

        Returns:
            The path written.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        return self._campaign.export_record(path)

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def export_report(self, path: str | Path) -> Path:
        """Write the Markdown report to a file.

        Args:
            path: Destination.

        Returns:
            The path written.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        return self._campaign.export_report(path)

    @classmethod
    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def from_json(cls, text: str, *, registry: ModelRegistry | None = None) -> Self:
        """Resume a study from its saved record, verifying every hash.

        Args:
            text: JSON from :meth:`to_json`.
            registry: Optional registry used to check the model references.

        Returns:
            The study in the saved state.

        Raises:
            CampaignIntegrityError: If the record fails a check.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        return cls._wrap(ExperimentCampaign.from_json(text, registry=registry))

    @classmethod
    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def _wrap(cls, campaign: ExperimentCampaign) -> Self:
        """Build a study around an existing campaign.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        study = cls.__new__(cls)
        _StudyBase.__init__(study, campaign)
        return study


class MeasurementStudy(_StudyBase):
    """A pure measurement study: no design stage, no randomization.

    Args:
        name: Study name.
        objective: JSON-safe description of the measurand and target.
        seed: Root seed of the record.
        budget: Cost and evaluation limits.
        constraints: Approved constraints (``reference_range``, ``max_runs``).
        models: Model references by role.
        unit: Unit symbol of the indications.
        reference_unit: Unit symbol of the reference values.
        synthetic: Whether every number is synthetic.
        registry: Optional registry used to check ``models``.

    References:
        [REF-JCGM-100-2008], [REF-UNCERTIS-REPORTING].

    """

    @_source("REF-JCGM-100-2008", where=None, relation="background")
    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def __init__(
        self,
        name: str,
        *,
        objective: Mapping[str, object],
        seed: int,
        budget: CampaignBudget | None = None,
        constraints: Mapping[str, object] | None = None,
        models: Mapping[str, ModelReference] | None = None,
        unit: str = "",
        reference_unit: str = "",
        synthetic: bool = False,
        registry: ModelRegistry | None = None,
    ) -> None:
        """Create the study in the draft state.

        References:
            [REF-JCGM-100-2008], [REF-UNCERTIS-REPORTING].

        """
        super().__init__(
            ExperimentCampaign(
                name,
                objective=objective,
                seed=seed,
                budget=budget,
                constraints=constraints,
                models=models,
                unit=unit,
                reference_unit=reference_unit,
                synthetic=synthetic,
                registry=registry,
            )
        )

    @_equation("EQ-STAT-007")
    @_source("REF-MONTGOMERY-2017", where=None, relation="background")
    def sequence(
        self,
        levels: Sequence[float],
        replicates: int,
        *,
        validation_levels: Sequence[float] = (),
        validation_replicates: int = 1,
        cost_per_run: float = 0.0,
        label: str = "",
    ) -> dict[str, Any]:
        """Issue the measurement sequence in the order given.

        The runs are in standard order (each level repeated in turn). That is
        a statement of what will be measured and when, not a randomization;
        the campaign flags an order that follows the level as confounded with
        time, and the flag stays in the record.

        Args:
            levels: Reference levels to measure.
            replicates: Replicates per level.
            validation_levels: Levels kept for the held-out check.
            validation_replicates: Replicates per held-out level.
            cost_per_run: Planned cost of one run.
            label: Free text.

        Returns:
            The stored plan.

        Raises:
            CampaignBudgetError: If the plan exceeds the cost budget.
            CampaignInputError: If an argument is invalid.

        References:
            [REF-MONTGOMERY-2017], [EQ-STAT-007].

        """
        return self._campaign.issue_plan(
            levels,
            replicates,
            validation_levels=validation_levels,
            validation_replicates=validation_replicates,
            randomize=False,
            cost_per_run=cost_per_run,
            label=label,
        )


class ExperimentalStudy(_StudyBase):
    """A designed experiment with a design stage and a randomization stage.

    Args:
        name: Study name.
        objective: JSON-safe description of the estimand and target.
        seed: Root seed of the record; the run order uses the child seed of
            the plan.
        budget: Cost and evaluation limits.
        constraints: Approved constraints (``reference_range``, ``max_runs``).
        models: Model references by role.
        unit: Unit symbol of the indications.
        reference_unit: Unit symbol of the reference values.
        synthetic: Whether every number is synthetic.
        registry: Optional registry used to check ``models``.

    References:
        [REF-MONTGOMERY-2017], [REF-UNCERTIS-REPORTING].

    """

    @_source("REF-MONTGOMERY-2017", where=None, relation="background")
    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def __init__(
        self,
        name: str,
        *,
        objective: Mapping[str, object],
        seed: int,
        budget: CampaignBudget | None = None,
        constraints: Mapping[str, object] | None = None,
        models: Mapping[str, ModelReference] | None = None,
        unit: str = "",
        reference_unit: str = "",
        synthetic: bool = False,
        registry: ModelRegistry | None = None,
    ) -> None:
        """Create the study in the draft state.

        References:
            [REF-MONTGOMERY-2017], [REF-UNCERTIS-REPORTING].

        """
        super().__init__(
            ExperimentCampaign(
                name,
                objective=objective,
                seed=seed,
                budget=budget,
                constraints=constraints,
                models=models,
                unit=unit,
                reference_unit=reference_unit,
                synthetic=synthetic,
                registry=registry,
            )
        )

    @_source("REF-MONTGOMERY-2017", where=None, relation="background")
    def design(
        self,
        levels: Sequence[float],
        replicates: int,
        *,
        validation_levels: Sequence[float] = (),
        validation_replicates: int = 1,
        cost_per_run: float = 0.0,
    ) -> ExperimentalDesign:
        """Check a candidate design against the constraints and the budget.

        The design is a value, not a record: nothing is appended to the
        campaign until :meth:`randomize` issues it. Checking it here lets a
        caller compare candidates before one is registered.

        Args:
            levels: Calibration reference levels, distinct.
            replicates: Replicates per calibration level.
            validation_levels: Held-out levels, distinct from ``levels``.
            validation_replicates: Replicates per held-out level, at most
                ``replicates``.
            cost_per_run: Planned cost of one run.

        Returns:
            The checked design with its run count and planned cost.

        Raises:
            CampaignInputError: If the levels, counts or constraints are
                invalid.
            CampaignBudgetError: If the planned cost exceeds the remaining
                budget.

        References:
            [REF-MONTGOMERY-2017]. No mathematical equation is evaluated.

        """
        config = self._campaign.to_dict()["config"]
        all_levels = [*levels, *validation_levels]
        problem = None
        if not levels or replicates < 1:
            problem = "a design needs levels and at least one replicate"
        elif len(set(all_levels)) != len(all_levels):
            problem = "calibration and validation levels must be distinct"
        elif validation_levels and not 1 <= validation_replicates <= replicates:
            problem = "validation_replicates must be between 1 and replicates"
        elif cost_per_run < 0.0 or not math.isfinite(cost_per_run):
            problem = "cost_per_run must be finite and non-negative"
        window = config["constraints"].get("reference_range")
        if problem is None and window is not None:
            if any(not float(window[0]) <= v <= float(window[1]) for v in all_levels):
                problem = f"a level lies outside the approved range {window}"
        runs = len(levels) * replicates + len(validation_levels) * (
            validation_replicates if validation_levels else 0
        )
        max_runs = config["constraints"].get("max_runs")
        if problem is None and max_runs is not None and runs > int(max_runs):
            problem = f"{runs} runs exceed the approved {max_runs}"
        if problem is not None:
            raise CampaignInputError(problem)
        remaining = self._campaign.ledger().remaining_cost
        planned = cost_per_run * runs
        if remaining is not None and planned > remaining + 1e-12:
            raise CampaignBudgetError(
                f"planned cost {planned:g} exceeds the remaining budget {remaining:g}"
            )
        return ExperimentalDesign(
            tuple(map(float, levels)),
            replicates,
            tuple(map(float, validation_levels)),
            validation_replicates,
            cost_per_run,
            runs,
            planned,
            remaining,
        )

    @_equation("EQ-STAT-007")
    @_source("REF-MONTGOMERY-2017", where=None, relation="background")
    def randomize(
        self, design: ExperimentalDesign, *, label: str = ""
    ) -> dict[str, Any]:
        """Issue a checked design with a randomized run order.

        Args:
            design: A design returned by :meth:`design`.
            label: Free text; the design summary is added to it.

        Returns:
            The stored plan, with its seed and order-level correlation.

        Raises:
            CampaignBudgetError: If the campaign refuses the cost.
            CampaignInputError: If the campaign refuses an argument.

        References:
            [REF-MONTGOMERY-2017], [EQ-STAT-007].

        """
        summary = f"design: {design.runs} runs, planned cost {design.planned_cost:g}"
        return self._campaign.issue_plan(
            design.levels,
            design.replicates,
            validation_levels=design.validation_levels,
            validation_replicates=design.validation_replicates,
            randomize=True,
            cost_per_run=design.cost_per_run,
            label=f"{label}; {summary}" if label else summary,
        )
