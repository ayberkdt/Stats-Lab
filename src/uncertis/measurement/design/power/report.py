"""Planning report: assumptions, power or precision, and Monte Carlo error.

A planning report is a record written before the data exist. It lists every
assumption with its unit and rationale, each planned quantity (power,
precision, cost) with its method and, when simulated, the Monte Carlo
standard error and the number of replications, plus warnings and the reason
the search for a design stopped. It renders to deterministic JSON and to
Markdown. It never contains observed-data power: power computed from an
observed effect is a function of the p-value and is not a planning quantity
[REF-HOENIG-HEISEY-2001].

References:
    [EQ-MEAS-PLAN-010], [REF-HOENIG-HEISEY-2001].

"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.measurement.design.power.spending_cost import SimulatedPower

__all__ = [
    "PlanningAssumption",
    "PlanningReport",
    "PlanningResult",
    "build_planning_report",
    "result_from_simulation",
]

PROSPECTIVE_NOTE = (
    "All quantities are prospective planning values computed from the stated "
    "assumptions; none is computed from observed data."
)


@dataclass(frozen=True)
class PlanningAssumption:
    """One assumption of a plan.

    Args:
        name: Short name, for example ``"sigma_between"``.
        value: Numeric or text value.
        unit: Physical unit, empty for dimensionless quantities.
        rationale: Why this value is assumed.

    References:
        [EQ-MEAS-PLAN-010].

    """

    name: str
    value: float | str
    unit: str
    rationale: str


@dataclass(frozen=True)
class PlanningResult:
    """One planned quantity with its method and Monte Carlo error.

    Args:
        quantity: What is reported, for example ``"power"``.
        value: The value.
        method: ``"analytic"``, ``"simulation"`` or another stated method.
        mcse: Monte Carlo standard error, ``None`` for analytic values.
        replications: Number of simulated data sets, ``None`` when analytic.
        failures: Failed analyses among the replications, ``None`` when
            analytic.
        note: Free-text remark.

    References:
        [EQ-MEAS-PLAN-010].

    """

    quantity: str
    value: float
    method: str
    mcse: float | None = None
    replications: int | None = None
    failures: int | None = None
    note: str = ""


@_equation("EQ-MEAS-PLAN-010")
def result_from_simulation(sim: SimulatedPower, note: str = "") -> PlanningResult:
    """Convert a simulated power into a report entry.

    Args:
        sim: The simulation result.
        note: Free-text remark.

    Returns:
        A :class:`PlanningResult` carrying the MCSE, replications and
        failures.

    References:
        [EQ-MEAS-PLAN-010].

    """
    return PlanningResult(
        sim.quantity,
        sim.power,
        "simulation",
        sim.mcse,
        sim.replications,
        sim.failures,
        note,
    )


@dataclass(frozen=True)
class PlanningReport:
    """A planning report ready for JSON or Markdown output.

    Args:
        title: Report title.
        objective: The effect, precision or decision target.
        assumptions: The stated assumptions.
        results: The planned quantities.
        warnings: Generated and supplied warnings.
        stop_reason: Why the design search ended (target reached, budget,
            infeasible floor, ...).
        prospective_note: Fixed statement that nothing is post hoc power.

    References:
        [EQ-MEAS-PLAN-010].

    """

    title: str
    objective: str
    assumptions: tuple[PlanningAssumption, ...]
    results: tuple[PlanningResult, ...]
    warnings: tuple[str, ...]
    stop_reason: str
    prospective_note: str = PROSPECTIVE_NOTE

    @_equation("EQ-MEAS-PLAN-010")
    def to_dict(self) -> dict[str, object]:
        """Return the report as a JSON-ready dictionary.

        Returns:
            Nested dictionaries and lists of builtin types.

        References:
            [EQ-MEAS-PLAN-010]. No mathematical equation is evaluated.

        """
        return {
            "title": self.title,
            "objective": self.objective,
            "prospective_note": self.prospective_note,
            "assumptions": [
                {
                    "name": a.name,
                    "value": a.value,
                    "unit": a.unit,
                    "rationale": a.rationale,
                }
                for a in self.assumptions
            ],
            "results": [
                {
                    "quantity": r.quantity,
                    "value": r.value,
                    "method": r.method,
                    "mcse": r.mcse,
                    "replications": r.replications,
                    "failures": r.failures,
                    "note": r.note,
                }
                for r in self.results
            ],
            "warnings": list(self.warnings),
            "stop_reason": self.stop_reason,
        }

    @_equation("EQ-MEAS-PLAN-010")
    def to_json(self) -> str:
        """Return the report as deterministic JSON text.

        Returns:
            Indented JSON with sorted keys; non-finite numbers are rejected.

        References:
            [EQ-MEAS-PLAN-010]. No mathematical equation is evaluated.

        """
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False)

    @_equation("EQ-MEAS-PLAN-010")
    def to_markdown(self) -> str:
        """Return the report as Markdown.

        Returns:
            A title, the objective, an assumptions table, a results table
            with the Monte Carlo error, warnings and the stop reason.

        References:
            [EQ-MEAS-PLAN-010]. No mathematical equation is evaluated.

        """
        lines = [f"# {self.title}", "", f"Objective: {self.objective}", ""]
        lines += [self.prospective_note, "", "## Assumptions", ""]
        lines += ["| Name | Value | Unit | Rationale |", "| --- | --- | --- | --- |"]
        for a in self.assumptions:
            lines.append(f"| {a.name} | {a.value} | {a.unit} | {a.rationale} |")
        lines += ["", "## Results", ""]
        lines += [
            "| Quantity | Value | Method | MCSE | Replications | Failures | Note |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for r in self.results:
            mcse = "" if r.mcse is None else f"{r.mcse:.3g}"
            reps = "" if r.replications is None else str(r.replications)
            fails = "" if r.failures is None else str(r.failures)
            lines.append(
                f"| {r.quantity} | {r.value:.6g} | {r.method} | {mcse} | "
                f"{reps} | {fails} | {r.note} |"
            )
        lines += ["", "## Warnings", ""]
        lines += [f"- {w}" for w in self.warnings] or ["- none"]
        lines += ["", f"Stop reason: {self.stop_reason}", ""]
        return "\n".join(lines)


@_equation("EQ-MEAS-PLAN-010")
@_scientific_method(
    "uncertis.build_planning_report", operation="measurement.design.planning_report"
)
def build_planning_report(
    title: str,
    objective: str,
    assumptions: Sequence[PlanningAssumption],
    results: Sequence[PlanningResult],
    *,
    stop_reason: str,
    warnings: Sequence[str] = (),
    mcse_tolerance: float = 0.01,
) -> PlanningReport:
    """Assemble a planning report and add the warnings it can derive.

    Args:
        title: Report title.
        objective: The effect, precision or decision target.
        assumptions: At least one assumption.
        results: At least one planned quantity with finite values.
        stop_reason: Why the design search ended.
        warnings: Extra warnings to keep.
        mcse_tolerance: Largest acceptable Monte Carlo standard error in the
            units of the estimate (a probability for power); larger values
            add a warning.

    Returns:
        The report with derived warnings appended: fit failures, a Monte
        Carlo error above ``mcse_tolerance``.

    Raises:
        ValueError: If a required field is empty or a value is not finite.

    References:
        [EQ-MEAS-PLAN-010].

    """
    if not title or not objective or not stop_reason:
        raise ValueError("title, objective and stop_reason must be non-empty")
    if not assumptions or not results:
        raise ValueError("at least one assumption and one result are required")
    if not math.isfinite(mcse_tolerance) or mcse_tolerance <= 0.0:
        raise ValueError("mcse_tolerance must be positive and finite")
    notes = list(warnings)
    for r in results:
        if not math.isfinite(r.value):
            raise ValueError(f"result {r.quantity!r} is not finite")
        if r.mcse is not None and not math.isfinite(r.mcse):
            raise ValueError(f"mcse of {r.quantity!r} is not finite")
        if r.failures:
            notes.append(
                f"{r.quantity}: {r.failures} of {r.replications} analyses failed "
                "and count as non-rejections in the unconditional rate."
            )
        if r.mcse is not None and r.mcse > mcse_tolerance:
            notes.append(
                f"{r.quantity}: Monte Carlo standard error {r.mcse:.3g} exceeds "
                f"the tolerance {mcse_tolerance:.3g}; use more replications."
            )
    return PlanningReport(
        title,
        objective,
        tuple(assumptions),
        tuple(results),
        tuple(notes),
        stop_reason,
    )
