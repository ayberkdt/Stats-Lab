"""One calibration campaign as a single reproducible report.

:func:`calibration_report` collects the run plan, the imported records, the
calibration fit, the held-out check, the conformity decision and the value
of the next measurement into a :class:`CalibrationReport` that serializes to
JSON (every number at full precision, with content hashes of the inputs)
and to Markdown (estimates rounded to the two significant digits of their
standard uncertainty).

A report states what was done and what failed: a held-out level outside its
limit or an inconclusive decision is written into the report, never dropped.

References:
    [REF-JCGM-100-2008, Section 7.2.6], [REF-JCGM-106-2012],
    [REF-JCGM-200-2012, entry 2.39].

"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field

from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.engineering.risk import ConformityResult, NormalValueOfInformation
from uncertis.measurement import HoldoutCheck, IndicationTable, StraightLineFit
from uncertis.measurement.design import RunPlan, order_level_correlation
from uncertis.uq import SourceGraph


@_source(
    "REF-JCGM-100-2008",
    where="Section 7.2.6",
    review="equation_read",
    relation="background",
    note=(
        "Advises retaining at most two significant uncertainty digits in "
        "general and rounding the estimate consistently."
    ),
)
@_scientific_method(
    "uncertis.round_to_uncertainty", operation="measurement.report.uncertainty_rounding"
)
def round_to_uncertainty(
    value: float, uncertainty: float, *, mode: str = "nearest"
) -> tuple[str, str]:
    """Round a standard uncertainty to two significant digits and the value alike.

    Args:
        value: Estimate.
        uncertainty: Non-negative standard uncertainty.
        mode: ``"nearest"`` rounds the uncertainty to the nearest two-digit
            value; ``"up"`` rounds it up, so the displayed uncertainty is
            never below the computed one. The value is always rounded to the
            nearest digit at the same position.

    Returns:
        The value and the uncertainty as text with the same number of
        decimals; a zero or non-finite uncertainty leaves the value at six
        significant digits.

    Raises:
        ValueError: If ``mode`` is not ``"nearest"`` or ``"up"``.

    References:
        [REF-JCGM-100-2008, Section 7.2.6]. No mathematical equation is
        evaluated.

    """
    if mode not in ("nearest", "up"):
        raise ValueError("mode must be 'nearest' or 'up'")
    if not math.isfinite(uncertainty) or uncertainty <= 0.0:
        return f"{value:.6g}", f"{uncertainty:g}"
    exponent = math.floor(math.log10(uncertainty))
    decimals = 1 - exponent
    step = 10.0**-decimals
    if mode == "up":
        # Nine significant digits absorb the representation error of u / step.
        uncertainty = math.ceil(round(uncertainty / step, 9)) * step
        if uncertainty >= 100.0 * step:
            decimals -= 1
            step *= 10.0
    if decimals > 0:
        return f"{value:.{decimals}f}", f"{uncertainty:.{decimals}f}"
    return (
        f"{round(value / step) * step:.0f}",
        f"{round(uncertainty / step) * step:.0f}",
    )


@dataclass(frozen=True)
class CalibrationReport:
    """Everything one calibration campaign produced.

    Args:
        title: Short title of the campaign.
        unit: Unit symbol of the indications.
        reference_unit: Unit symbol of the reference values.
        plan: The run plan, or ``None`` if none was recorded.
        table: Imported indications.
        fit: Calibration line.
        holdout: Held-out level check, or ``None``.
        conformity: Conformity decision for the item, or ``None``.
        value_of_information: Named measurement options and their value of
            information.
        source_graph: Measurement sources, or ``None``.
        notes: Free-text statements to carry into the report.

    References:
        [REF-JCGM-100-2008], [REF-JCGM-106-2012]. No mathematical equation
        is evaluated.

    """

    title: str
    unit: str
    reference_unit: str
    plan: RunPlan | None
    table: IndicationTable
    fit: StraightLineFit
    holdout: HoldoutCheck | None = None
    conformity: ConformityResult | None = None
    value_of_information: Mapping[str, NormalValueOfInformation] = field(
        default_factory=dict
    )
    source_graph: SourceGraph | None = None
    notes: tuple[str, ...] = ()

    @property
    @_source("REF-JCGM-106-2012", where=None, relation="background")
    def failures(self) -> tuple[str, ...]:
        """Return the checks that did not pass, as sentences.

        References:
            [REF-JCGM-106-2012]. No mathematical equation is evaluated.

        """
        out = []
        if not self.fit.converged:
            out.append(f"{self.fit.method} fit did not converge")
        if self.holdout is not None and not self.holdout.passed:
            out.append(
                f"held-out level {self.holdout.reference:g} {self.reference_unit}: "
                f"|normalized error| {abs(self.holdout.normalized_error):.3g} "
                f"exceeds the limit {self.holdout.limit:g}"
            )
        if self.conformity is not None and self.conformity.decision != "accept":
            out.append(f"conformity decision: {self.conformity.decision}")
        if self.plan is not None and not self.plan.randomized:
            out.append("run order not randomized: levels are confounded with time")
        return tuple(out)

    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible mapping at full precision.

        Returns:
            The report as nested mappings and lists.

        References:
            [REF-JCGM-100-2008]. No mathematical equation is evaluated.

        """
        fit = self.fit
        data: dict[str, object] = {
            "title": self.title,
            "unit": self.unit,
            "reference_unit": self.reference_unit,
            "records": {
                "source": self.table.source,
                "content_sha256": self.table.content_hash(),
                "n_records": len(self.table.records),
                "n_complete": len(self.table.complete()),
                "excluded": [
                    {
                        "record_id": r.record_id,
                        "status": r.status,
                        "missing": r.indication is None,
                    }
                    for r in self.table.excluded()
                ],
            },
            "fit": {
                "method": fit.method,
                "slope": fit.slope,
                "intercept": fit.intercept,
                "covariance": None
                if fit.covariance is None
                else [list(r) for r in fit.covariance],
                "standard_error_convention": fit.standard_error_convention,
                "scaled_covariance": (
                    None
                    if fit.scaled_covariance is None
                    else [list(r) for r in fit.scaled_covariance]
                ),
                "objective": fit.objective,
                "dof": fit.dof,
                "iterations": fit.iterations,
                "converged": fit.converged,
            },
            "failures": list(self.failures),
            "notes": list(self.notes),
        }
        if self.plan is not None:
            data["plan"] = {
                "randomized": self.plan.randomized,
                "seed": self.plan.seed,
                "replicates": self.plan.replicates,
                "levels": list(self.plan.levels),
                "order_level_correlation": (
                    order_level_correlation(self.plan)
                    if len(self.plan.levels) > 1
                    else None
                ),
                "runs": self.plan.to_rows(),
            }
        if self.holdout is not None:
            h = self.holdout
            data["holdout"] = {
                "reference": h.reference,
                "u_reference": h.u_reference,
                "indication": h.indication,
                "predicted_reference": h.prediction.x,
                "u_predicted_reference": h.prediction.u_first_order,
                "normalized_error": h.normalized_error,
                "limit": h.limit,
                "passed": h.passed,
            }
        if self.conformity is not None:
            c = self.conformity
            data["conformity"] = {
                "decision": str(c.decision),
                "conformance_probability": c.conformance_probability,
                "specific_risk": c.specific_risk,
                "accept_threshold": c.accept_threshold,
                "reject_threshold": c.reject_threshold,
                "interpretation": c.interpretation,
            }
        if self.value_of_information:
            data["value_of_information"] = {
                name: {
                    "evpi": v.evpi,
                    "evsi": v.evsi,
                    "cost": v.cost,
                    "net_value": v.net_value,
                    "preposterior_sd": v.preposterior_sd,
                }
                for name, v in self.value_of_information.items()
            }
        if self.source_graph is not None:
            data["sources"] = {
                "content_sha256": self.source_graph.content_hash(),
                "graph": self.source_graph.to_dict(),
            }
        return data

    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def to_json(self) -> str:
        """Return the report as indented JSON text.

        Returns:
            JSON with sorted keys; non-finite numbers are rejected.

        References:
            [REF-JCGM-100-2008]. No mathematical equation is evaluated.

        """
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False)

    @_source(
        "REF-JCGM-100-2008",
        where="Section 7.2.6",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (www.bipm.org).",
    )
    def to_markdown(self) -> str:
        """Return a human-readable Markdown summary.

        Estimates are rounded to the two significant digits of their
        standard uncertainty; failures are listed first.

        Returns:
            Markdown text.

        References:
            [REF-JCGM-100-2008, Section 7.2.6]. No mathematical equation is
            evaluated.

        """
        fit = self.fit
        lines = [f"# {self.title}", ""]
        failures = self.failures
        if failures:
            lines += ["**Failed checks**", ""] + [f"- {f}" for f in failures] + [""]
        else:
            lines += ["All recorded checks passed.", ""]
        lines += [
            f"Records: {len(self.table.complete())} used of {len(self.table.records)}"
            f" (SHA-256 `{self.table.content_hash()[:12]}`).",
            "",
            f"## Calibration line ({fit.method}, indication in {self.unit})",
            "",
            "| Coefficient | Estimate | Standard uncertainty |",
            "|---|---:|---:|",
        ]
        for name, value, u in (
            ("Slope", fit.slope, fit.u_slope),
            ("Intercept", fit.intercept, fit.u_intercept),
        ):
            if u is None:
                lines.append(f"| {name} | {value:.6g} | not given |")
            else:
                v_text, u_text = round_to_uncertainty(value, u)
                lines.append(f"| {name} | {v_text} | {u_text} |")
        lines += [
            "",
            f"Standard-error convention: {fit.standard_error_convention}.",
            "",
        ]
        if self.holdout is not None:
            h = self.holdout
            x_text, u_text = round_to_uncertainty(
                h.prediction.x, h.prediction.u_first_order
            )
            verdict = "passed" if h.passed else "FAILED"
            lines += [
                "## Held-out level",
                "",
                f"Reference {h.reference:g} {self.reference_unit}; predicted {x_text} "
                f"± {u_text} {self.reference_unit} (standard uncertainty); normalized "
                f"error {h.normalized_error:.2f} against the limit "
                f"{h.limit:g}: {verdict}.",
                "",
            ]
        if self.conformity is not None:
            c = self.conformity
            risk = "none" if c.specific_risk is None else f"{c.specific_risk:.3g}"
            lines += [
                "## Conformity",
                "",
                f"Decision: **{c.decision}**; conformance probability "
                f"{c.conformance_probability:.3g}; specific risk {risk}; rule: "
                f"accept at p >= {c.accept_threshold:g}, "
                f"reject at p <= {c.reject_threshold:g}.",
                "",
            ]
        if self.value_of_information:
            lines += [
                "## Value of the next measurement",
                "",
                "| Option | EVSI | Cost | Net value |",
                "|---|---:|---:|---:|",
            ]
            ranked = sorted(
                self.value_of_information.items(), key=lambda kv: -kv[1].net_value
            )
            for name, v in ranked:
                lines.append(
                    f"| {name} | {v.evsi:.3g} | {v.cost:.3g} | {v.net_value:.3g} |"
                )
            lines.append("")
        if self.plan is not None:
            order = (
                "randomized" if self.plan.randomized else "standard (not randomized)"
            )
            seed = "" if self.plan.seed is None else f", seed {self.plan.seed}"
            lines += [
                "## Run plan",
                "",
                f"{len(self.plan.runs)} runs, {order}{seed}.",
                "",
            ]
        if self.notes:
            lines += ["## Notes", ""] + [f"- {n}" for n in self.notes] + [""]
        return "\n".join(lines)


@_source(
    "REF-JCGM-100-2008",
    where="Sections 7.2.2-7.2.3 and 7.2.6",
    review="locator_checked",
    relation="background",
    note=(
        "These sections state the reporting requirements relevant to the "
        "report; its software schema is separate."
    ),
)
@_source(
    "REF-JCGM-106-2012",
    where=None,
    review="pending",
    relation="background",
    note=(
        "The guide defines individual conformance concepts; an exact source for "
        "this report assembly and schema was not located."
    ),
)
@_scientific_method(
    "uncertis.calibration_report", operation="measurement.calibration.report"
)
def calibration_report(
    title: str,
    *,
    unit: str,
    reference_unit: str,
    table: IndicationTable,
    fit: StraightLineFit,
    plan: RunPlan | None = None,
    holdout: HoldoutCheck | None = None,
    conformity: ConformityResult | None = None,
    value_of_information: Mapping[str, NormalValueOfInformation] | None = None,
    source_graph: SourceGraph | None = None,
    notes: tuple[str, ...] = (),
) -> CalibrationReport:
    """Assemble a calibration report.

    Args:
        title: Short title.
        unit: Unit symbol of the indications.
        reference_unit: Unit symbol of the reference values.
        table: Imported indications.
        fit: Calibration line.
        plan: Run plan.
        holdout: Held-out level check.
        conformity: Conformity decision.
        value_of_information: Named options and their value of information.
        source_graph: Measurement sources.
        notes: Statements to carry into the report.

    Returns:
        The report.

    References:
        [REF-JCGM-100-2008], [REF-JCGM-106-2012]. No mathematical equation
        is evaluated.

    """
    return CalibrationReport(
        title,
        unit,
        reference_unit,
        plan,
        table,
        fit,
        holdout,
        conformity,
        dict(value_of_information or {}),
        source_graph,
        tuple(notes),
    )
