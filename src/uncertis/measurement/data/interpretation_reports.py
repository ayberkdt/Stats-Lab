"""Interpretation records and reports for scientific claims.

A number becomes a scientific statement only when it is tied to the
protocol, the estimand, the analysis model and the data. This module holds
that tie as plain data:

- :class:`ScientificObjective`: estimand, population, response and contrast
  with units, minimum meaningful effect, hypothesis family, endpoint role,
  decision margin, prospective plan, and the design (randomized or
  observational) with the experimental unit or the causal assumptions
  [EQ-MEAS-INT-009].
- :class:`InterpretationRecord`: the exact numerical result, the interval
  with its semantics (kind, level, sides, pointwise or simultaneous), the
  decision rule and the decision it gave, a validation label that needs a
  clean run-level leakage report before it may read "validated", the
  alternative analyses, and a :class:`ResultEvidence` carrying the
  assumptions, scope, warnings and provenance [EQ-MEAS-INT-009].
- :func:`interpretation_from_equivalence` and
  :func:`interpretation_from_noninferiority`: records whose decision is
  derived from an existing TOST or noninferiority result, never typed in.
- :func:`interpretation_report`: a Markdown report generated from the
  record. It never writes a "confirmed theory" phrase; a post-hoc or
  exploratory claim carries an exploratory label that the record cannot
  drop.

Not in this module: noninferiority and equivalence for a ratio of means,
equivalence for a difference of proportions, and functional analysis.
Noninferiority for a difference of two proportions is in
:mod:`uncertis.measurement.comparison.noninferiority`, meta-regression with
moderators in :mod:`uncertis.measurement.comparison.meta_regression`, and
Kenward-Roger degrees of freedom in
:func:`uncertis.stats.inference.kenward_roger_test`.

Experimental (unreleased; ADR-0179).

References:
    [REF-SCHUIRMANN-1987], [REF-NIST-FIPS-180-4]. Equation
    [EQ-MEAS-INT-009].

"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import nonempty_text as _text
from uncertis.core.evidence_records import (
    RECORD_SCHEMA_VERSION,
    ResultEvidence,
    canonical_json,
    sha256_digest,
)
from uncertis.measurement.data.interpretation import EquivalenceSummary
from uncertis.measurement.data.run_leakage import RunLeakageReport
from uncertis.measurement.quality_control.unbalanced_studies import NoninferiorityResult

__all__ = [
    "InterpretationRecord",
    "ScientificObjective",
    "interpretation_from_equivalence",
    "interpretation_from_noninferiority",
    "interpretation_report",
]

_DESIGNS = ("randomized", "observational")
_ROLES = ("primary", "secondary", "exploratory")
_STATUSES = ("confirmatory", "exploratory")
_DECISIONS = ("supported", "not-supported", "inconclusive")
_INTERVAL_KINDS = (
    "confidence",
    "credible",
    "prediction",
    "tolerance",
    "gum-coverage",
)
_SIDES = ("two-sided", "lower-bound", "upper-bound")
_REACH = ("single", "pointwise", "joint", "simultaneous")
_EFFECT_KINDS = ("physical", "standardized")
_VALIDATION = ("none", "calibrated", "validated")


@_equation("EQ-MEAS-INT-009")
def _texts(values: Sequence[str], name: str) -> tuple[str, ...]:
    """Return text items as a tuple, refusing a bare string.

    Args:
        values: Sequence of text.
        name: Field name for the message.

    Returns:
        The items.

    Raises:
        ValueError: If ``values`` is one string or an item is not text.

    References:
        [EQ-MEAS-INT-009]. No mathematical equation is evaluated.

    """
    if isinstance(values, str):
        raise ValueError(f"{name} must be a sequence of text, not one string")
    items = tuple(values)
    if not all(isinstance(item, str) and item.strip() for item in items):
        raise ValueError(f"{name} must contain only nonempty text")
    return items


@_equation("EQ-MEAS-INT-009")
def _number(value: object, name: str) -> float:
    """Return a finite real number.

    Args:
        value: Candidate number.
        name: Field name for the message.

    Returns:
        The value as a float.

    Raises:
        ValueError: If the value is a bool, not a real, or not finite.

    References:
        [EQ-MEAS-INT-009]. No mathematical equation is evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


@_equation("EQ-MEAS-INT-009")
def _choice(value: str, allowed: tuple[str, ...], name: str) -> str:
    """Return a value after checking that it is one of the allowed texts.

    Args:
        value: Candidate.
        allowed: Allowed values.
        name: Field name for the message.

    Returns:
        The value.

    Raises:
        ValueError: If the value is not allowed.

    References:
        [EQ-MEAS-INT-009]. No mathematical equation is evaluated.

    """
    if value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}")
    return value


@_equation("EQ-MEAS-INT-009")
def _check_kind(document: Mapping[str, Any], kind: str) -> None:
    """Refuse a document of another kind or schema version.

    Args:
        document: Parsed record.
        kind: Expected kind.

    Raises:
        ValueError: If the kind or the schema version differs.

    References:
        [EQ-MEAS-INT-009]. No mathematical equation is evaluated.

    """
    if document.get("kind") != kind:
        raise ValueError(f"document is not a {kind} record")
    if document.get("schema_version") != RECORD_SCHEMA_VERSION:
        raise ValueError(
            f"unknown {kind} schema version {document.get('schema_version')!r}"
        )


@dataclass(frozen=True)
class ScientificObjective:
    """What a scientific claim is about, fixed before the analysis.

    Attributes:
        estimand: The quantity the claim concerns.
        population: Population or domain it refers to.
        response: The measured response, with its unit in the text.
        contrast: The comparison or contrast made.
        units: Unit of the effect, or empty text for a dimensionless one.
        design: ``"randomized"`` or ``"observational"``.
        experimental_unit: The unit at which the effect is inferred; needed
            for a randomized design.
        causal_assumptions: Stated causal assumptions; needed for an
            observational design, where association is not a causal effect.
        minimum_meaningful_effect: Smallest effect of scientific interest,
            or ``None``.
        hypothesis_family: Family of the hypothesis, for example
            ``"equivalence"``.
        endpoint_role: ``"primary"``, ``"secondary"`` or ``"exploratory"``.
        decision_margin: Predeclared margin, or ``None``.
        prospective_plan: Identifier of the analysis plan fixed in advance;
            empty text if there was none.
        post_hoc: Whether the hypothesis was formed after seeing the data.

    References:
        [EQ-MEAS-INT-009]. No mathematical equation is evaluated.

    """

    estimand: str
    population: str
    response: str
    contrast: str
    units: str = ""
    design: str = "randomized"
    experimental_unit: str = ""
    causal_assumptions: tuple[str, ...] = ()
    minimum_meaningful_effect: float | None = None
    hypothesis_family: str = "two-sided"
    endpoint_role: str = "primary"
    decision_margin: float | None = None
    prospective_plan: str = ""
    post_hoc: bool = False

    @_equation("EQ-MEAS-INT-009")
    def __post_init__(self) -> None:
        """Validate the objective.

        Raises:
            ValueError: If a required text is empty, the design or role is
                unknown, a randomized design names no experimental unit, an
                observational design states no causal assumption, or a
                number is not finite.

        References:
            [EQ-MEAS-INT-009]. No mathematical equation is evaluated.

        """
        for name in ("estimand", "population", "response", "contrast"):
            _text(getattr(self, name), name)
        _choice(self.design, _DESIGNS, "design")
        _choice(self.endpoint_role, _ROLES, "endpoint_role")
        _text(self.hypothesis_family, "hypothesis_family")
        object.__setattr__(
            self,
            "causal_assumptions",
            _texts(self.causal_assumptions, "causal_assumptions"),
        )
        if self.design == "randomized" and not self.experimental_unit.strip():
            raise ValueError("a randomized design needs the experimental unit")
        if self.design == "observational" and not self.causal_assumptions:
            raise ValueError("an observational design needs stated causal assumptions")
        for name in ("minimum_meaningful_effect", "decision_margin"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _number(value, name))
        if not isinstance(self.post_hoc, bool):
            raise ValueError("post_hoc must be a bool")

    @property
    @_equation("EQ-MEAS-INT-009")
    def exploratory(self) -> bool:
        """Return whether the objective is post hoc or an exploratory endpoint.

        References:
            [EQ-MEAS-INT-009]. No mathematical equation is evaluated.

        """
        return self.post_hoc or self.endpoint_role == "exploratory"

    @_equation("EQ-MEAS-INT-009")
    def as_dict(self) -> dict[str, Any]:
        """Return the objective as plain data.

        References:
            [EQ-MEAS-INT-009]. No mathematical equation is evaluated.

        """
        return {
            "estimand": self.estimand,
            "population": self.population,
            "response": self.response,
            "contrast": self.contrast,
            "units": self.units,
            "design": self.design,
            "experimental_unit": self.experimental_unit,
            "causal_assumptions": list(self.causal_assumptions),
            "minimum_meaningful_effect": self.minimum_meaningful_effect,
            "hypothesis_family": self.hypothesis_family,
            "endpoint_role": self.endpoint_role,
            "decision_margin": self.decision_margin,
            "prospective_plan": self.prospective_plan,
            "post_hoc": self.post_hoc,
        }

    @classmethod
    @_equation("EQ-MEAS-INT-009")
    def from_dict(cls, doc: Mapping[str, Any]) -> ScientificObjective:
        """Rebuild an objective from :meth:`as_dict` data.

        Args:
            doc: Plain data.

        Returns:
            The objective.

        References:
            [EQ-MEAS-INT-009]. No mathematical equation is evaluated.

        """
        return cls(
            doc["estimand"],
            doc["population"],
            doc["response"],
            doc["contrast"],
            doc["units"],
            doc["design"],
            doc["experimental_unit"],
            tuple(doc["causal_assumptions"]),
            doc["minimum_meaningful_effect"],
            doc["hypothesis_family"],
            doc["endpoint_role"],
            doc["decision_margin"],
            doc["prospective_plan"],
            doc["post_hoc"],
        )


@dataclass(frozen=True)
class InterpretationRecord:
    """A scientific claim with its numbers, decision rule and evidence.

    Attributes:
        record_id: Identifier of the claim.
        claim: The claim as one sentence, written from the result.
        objective: The :class:`ScientificObjective`.
        protocol_id: Protocol the data were collected under.
        analysis_model: The analysis model, in words.
        effect: Point estimate of the effect.
        effect_kind: ``"physical"`` or ``"standardized"``.
        effect_denominator: What a standardized effect is divided by; needed
            for ``"standardized"``.
        interval: ``(low, high)``; an open end is ``None`` for a one-sided
            bound.
        interval_kind: ``"confidence"``, ``"credible"``, ``"prediction"``,
            ``"tolerance"`` or ``"gum-coverage"``.
        level: Level of the interval, in ``(0, 1)``.
        sides: ``"two-sided"``, ``"lower-bound"`` or ``"upper-bound"``.
        reach: ``"single"``, ``"pointwise"``, ``"joint"`` or
            ``"simultaneous"``.
        decision_rule: The rule, in words, with the margins it uses.
        decision: ``"supported"``, ``"not-supported"`` or ``"inconclusive"``.
        evidential_status: ``"confirmatory"`` or ``"exploratory"``; an
            exploratory objective cannot be confirmatory.
        numbers: Further exact numbers (p-values, margins, standard errors).
        p_value: p-value of the test named in the rule, or ``None``.
        validation_label: ``"none"``, ``"calibrated"`` or ``"validated"``;
            ``"validated"`` needs a clean ``leakage`` report.
        leakage: Run-level leakage report of the calibration and validation
            sets, or ``None``.
        alternatives: Alternative analyses that were or should be run.
        evidence: :class:`ResultEvidence` with the method, assumptions,
            valid scope, warnings, data identifiers and hash, seeds and
            references.

    References:
        [EQ-MEAS-INT-009]. No mathematical equation is evaluated.

    """

    record_id: str
    claim: str
    objective: ScientificObjective
    protocol_id: str
    analysis_model: str
    effect: float
    interval: tuple[float | None, float | None]
    level: float
    decision_rule: str
    decision: str
    evidence: ResultEvidence
    effect_kind: str = "physical"
    effect_denominator: str = ""
    interval_kind: str = "confidence"
    sides: str = "two-sided"
    reach: str = "single"
    evidential_status: str = "confirmatory"
    numbers: Mapping[str, float] = field(default_factory=dict)
    p_value: float | None = None
    validation_label: str = "none"
    leakage: RunLeakageReport | None = None
    alternatives: tuple[str, ...] = ()

    @_equation("EQ-MEAS-INT-009")
    def __post_init__(self) -> None:
        """Validate and normalize every field.

        Raises:
            ValueError: If an identifier or the decision rule is empty, no
                data are named, a category is unknown, the interval is
                malformed or does not contain the effect, a standardized
                effect names no denominator, an exploratory objective is
                labelled confirmatory, or ``"validated"`` is claimed without
                a clean leakage report.

        References:
            [EQ-MEAS-INT-009]. No mathematical equation is evaluated.

        """
        for name in ("record_id", "claim", "protocol_id", "analysis_model"):
            _text(getattr(self, name), name)
        _text(self.decision_rule, "decision_rule")
        if not isinstance(self.objective, ScientificObjective):
            raise ValueError("objective must be a ScientificObjective")
        if not isinstance(self.evidence, ResultEvidence):
            raise ValueError("evidence must be a ResultEvidence")
        if not self.evidence.data_ids:
            raise ValueError("the evidence must name the data it used")
        if not self.evidence.assumptions:
            raise ValueError("the evidence must state its assumptions")
        _choice(self.effect_kind, _EFFECT_KINDS, "effect_kind")
        if self.effect_kind == "standardized":
            _text(self.effect_denominator, "effect_denominator")
        _choice(self.interval_kind, _INTERVAL_KINDS, "interval_kind")
        _choice(self.sides, _SIDES, "sides")
        _choice(self.reach, _REACH, "reach")
        _choice(self.decision, _DECISIONS, "decision")
        _choice(self.evidential_status, _STATUSES, "evidential_status")
        _choice(self.validation_label, _VALIDATION, "validation_label")
        object.__setattr__(self, "effect", _number(self.effect, "effect"))
        level = _number(self.level, "level")
        if not 0.0 < level < 1.0:
            raise ValueError("level must lie in (0, 1)")
        object.__setattr__(self, "level", level)
        low, high = self.interval
        low = None if low is None else _number(low, "interval")
        high = None if high is None else _number(high, "interval")
        expected = {
            "two-sided": (True, True),
            "lower-bound": (True, False),
            "upper-bound": (False, True),
        }[self.sides]
        if (low is not None, high is not None) != expected:
            raise ValueError(f"interval ends do not match sides={self.sides!r}")
        if low is not None and high is not None and low > high:
            raise ValueError("interval low must not exceed high")
        if (low is not None and low > self.effect) or (
            high is not None and high < self.effect
        ):
            raise ValueError("the interval must contain the effect")
        object.__setattr__(self, "interval", (low, high))
        if self.objective.exploratory and self.evidential_status != "exploratory":
            raise ValueError(
                "a post-hoc or exploratory objective must be labelled exploratory"
            )
        numbers = {k: _number(v, f"numbers[{k}]") for k, v in self.numbers.items()}
        object.__setattr__(self, "numbers", numbers)
        if self.p_value is not None:
            p = _number(self.p_value, "p_value")
            if not 0.0 <= p <= 1.0:
                raise ValueError("p_value must lie in [0, 1]")
            object.__setattr__(self, "p_value", p)
        if self.validation_label == "validated" and (
            self.leakage is None or not self.leakage.clean
        ):
            raise ValueError(
                "'validated' needs a clean run-level leakage report; label the "
                "result 'calibrated' otherwise"
            )
        object.__setattr__(
            self, "alternatives", _texts(self.alternatives, "alternatives")
        )

    @_equation("EQ-MEAS-INT-009")
    def as_dict(self) -> dict[str, Any]:
        """Return the record as plain data with its kind and schema version.

        References:
            [EQ-MEAS-INT-009]. No mathematical equation is evaluated.

        """
        leak = self.leakage
        return {
            "kind": "InterpretationRecord",
            "schema_version": RECORD_SCHEMA_VERSION,
            "record_id": self.record_id,
            "claim": self.claim,
            "objective": self.objective.as_dict(),
            "protocol_id": self.protocol_id,
            "analysis_model": self.analysis_model,
            "effect": self.effect,
            "effect_kind": self.effect_kind,
            "effect_denominator": self.effect_denominator,
            "interval": list(self.interval),
            "interval_kind": self.interval_kind,
            "level": self.level,
            "sides": self.sides,
            "reach": self.reach,
            "decision_rule": self.decision_rule,
            "decision": self.decision,
            "evidential_status": self.evidential_status,
            "numbers": dict(self.numbers),
            "p_value": self.p_value,
            "validation_label": self.validation_label,
            "leakage": None
            if leak is None
            else {
                "shared_runs": list(leak.shared_runs),
                "shared_records": list(leak.shared_records),
                "missing_run_calibration": list(leak.missing_run_calibration),
                "missing_run_validation": list(leak.missing_run_validation),
                "n_calibration_runs": leak.n_calibration_runs,
                "n_validation_runs": leak.n_validation_runs,
            },
            "alternatives": list(self.alternatives),
            "evidence": self.evidence.as_dict(),
        }

    @_equation("EQ-MEAS-INT-009")
    def canonical_json(self) -> str:
        """Return the canonical JSON text of the record.

        References:
            [EQ-MEAS-INT-009]. No mathematical equation is evaluated.

        """
        return canonical_json(self.as_dict())

    @_equation("EQ-MEAS-INT-009")
    @_source(
        "REF-NIST-FIPS-180-4",
        where="Section 6.2",
        review="locator_checked",
        relation="background",
    )
    def digest(self) -> str:
        """Return the SHA-256 digest of the canonical JSON.

        References:
            [REF-NIST-FIPS-180-4], [EQ-MEAS-INT-009]. No mathematical
            equation is evaluated.

        """
        return sha256_digest(self.canonical_json())

    @classmethod
    @_equation("EQ-MEAS-INT-009")
    def from_json(cls, text: str) -> InterpretationRecord:
        """Rebuild a record from canonical JSON.

        Args:
            text: JSON from :meth:`canonical_json`.

        Returns:
            The record.

        Raises:
            ValueError: If the kind or schema version is unknown, or a rule
                of the record is violated.

        References:
            [EQ-MEAS-INT-009]. No mathematical equation is evaluated.

        """
        doc = json.loads(text)
        _check_kind(doc, "InterpretationRecord")
        leak = doc["leakage"]
        report = (
            None
            if leak is None
            else RunLeakageReport(
                tuple(leak["shared_runs"]),
                tuple(leak["shared_records"]),
                tuple(leak["missing_run_calibration"]),
                tuple(leak["missing_run_validation"]),
                leak["n_calibration_runs"],
                leak["n_validation_runs"],
            )
        )
        low, high = doc["interval"]
        return cls(
            doc["record_id"],
            doc["claim"],
            ScientificObjective.from_dict(doc["objective"]),
            doc["protocol_id"],
            doc["analysis_model"],
            doc["effect"],
            (low, high),
            doc["level"],
            doc["decision_rule"],
            doc["decision"],
            ResultEvidence.from_json(canonical_json(doc["evidence"])),
            doc["effect_kind"],
            doc["effect_denominator"],
            doc["interval_kind"],
            doc["sides"],
            doc["reach"],
            doc["evidential_status"],
            doc["numbers"],
            doc["p_value"],
            doc["validation_label"],
            report,
            tuple(doc["alternatives"]),
        )


@_equation("EQ-MEAS-INT-009")
def _number_text(value: float | None) -> str:
    """Return a number with ten significant digits, or an open-end mark.

    Args:
        value: The number or ``None``.

    Returns:
        The text.

    References:
        [EQ-MEAS-INT-009]. No mathematical equation is evaluated.

    """
    return "open" if value is None else format(value, ".10g")


_GUIDANCE = {
    "supported": (
        "The decision rule was met on these data and this scope. That is a "
        "statement about the rule, not a proof of the hypothesis behind it."
    ),
    "not-supported": (
        "The data speak against the claim under the stated rule. Check the "
        "assumptions and the margin before reading this as the absence of any "
        "effect."
    ),
    "inconclusive": (
        "The rule was not met and was not contradicted. Failing to reject a "
        "difference is not equivalence, and failing to show noninferiority "
        "is not inferiority. More data of the same kind narrow the interval; "
        "they do not resolve an ambiguity that comes from the design, the "
        "model or an unmeasured confounder."
    ),
}


@_equation("EQ-MEAS-INT-009")
@_scientific_method(
    "uncertis.interpretation_report",
    operation="measurement.interpretation.record_report",
)
def interpretation_report(record: InterpretationRecord) -> str:
    """Return a Markdown report generated from an interpretation record.

    The report repeats the numbers and labels of the record and adds no
    conclusion of its own. A p-value is reported with the reminder that it is
    not the probability that a hypothesis is true; an exploratory claim is
    headed as exploratory; a result that is not labelled ``validated`` is not
    called so.

    Args:
        record: The record.

    Returns:
        Markdown text ending with a newline.

    References:
        [EQ-MEAS-INT-009]. No mathematical equation is evaluated.

    """
    obj = record.objective
    ev = record.evidence
    lines = [f"# Interpretation record {record.record_id}", ""]
    if record.evidential_status == "exploratory":
        lines += [
            "**EXPLORATORY**: post-hoc or exploratory claim; not a confirmation.",
            "",
        ]
    lines += [
        "## Claim",
        "",
        record.claim,
        "",
        "## Estimand",
        "",
        f"- Estimand: {obj.estimand}",
        f"- Population: {obj.population}",
        f"- Response: {obj.response}",
        f"- Contrast: {obj.contrast}",
        f"- Unit of the effect: {obj.units or 'dimensionless'}",
        f"- Design: {obj.design}",
    ]
    if obj.experimental_unit:
        lines.append(f"- Experimental unit: {obj.experimental_unit}")
    for item in obj.causal_assumptions:
        lines.append(f"- Causal assumption: {item}")
    lines += ["", "## Result", ""]
    effect = _number_text(record.effect)
    if record.effect_kind == "standardized":
        effect += f" (standardized; denominator: {record.effect_denominator})"
    low, high = (_number_text(v) for v in record.interval)
    lines += [
        f"- Effect: {effect}",
        f"- Interval: [{low}, {high}]",
        f"- Interval semantics: {record.level:.6g} {record.interval_kind}, "
        f"{record.sides}, {record.reach}",
    ]
    if record.p_value is not None:
        lines.append(
            f"- p-value: {_number_text(record.p_value)} (not the probability "
            "that a hypothesis is true)"
        )
    for key in sorted(record.numbers):
        lines.append(f"- {key}: {_number_text(record.numbers[key])}")
    lines += [
        "",
        "## Decision",
        "",
        f"- Rule: {record.decision_rule}",
        f"- Decision: {record.decision}",
        f"- Evidential status: {record.evidential_status}",
        f"- Validation label: {record.validation_label}",
        f"- Prospective plan: {obj.prospective_plan or 'none'}",
        "",
        _GUIDANCE[record.decision],
        "",
        "## Assumptions and scope",
        "",
    ]
    lines += [f"- {item}" for item in ev.assumptions]
    lines += [f"- Valid scope: {ev.valid_scope or 'not stated'}", ""]
    lines += ["## Warnings", ""]
    lines += [f"- {item}" for item in ev.warnings] or ["- none"]
    lines += ["", "## Alternative analyses", ""]
    lines += [f"- {item}" for item in record.alternatives] or ["- none stated"]
    lines += [
        "",
        "## Provenance",
        "",
        f"- Protocol: {record.protocol_id}",
        f"- Analysis model: {record.analysis_model}",
        f"- Method: {ev.method}",
        f"- Data: {', '.join(ev.data_ids)}",
        f"- Data hash: {ev.data_hash or 'not stated'}",
        f"- References: {', '.join(ev.references) or 'none'}",
        f"- Record digest: {record.digest()}",
        "",
    ]
    return "\n".join(lines)


@_equation("EQ-MEAS-INT-009")
def _evidence(
    record_id: str,
    method: str,
    semantic_kind: str,
    assumptions: Sequence[str],
    valid_scope: str,
    data_ids: Sequence[str],
    data_hash: str,
    warnings: Sequence[str],
) -> ResultEvidence:
    """Build the evidence record of a derived interpretation.

    Args:
        record_id: Identifier used for the evidence.
        method: Method name.
        semantic_kind: What the number means.
        assumptions: Assumptions of the result.
        valid_scope: Valid scope.
        data_ids: Data identifiers.
        data_hash: Data digest or empty text.
        warnings: Warnings.

    Returns:
        The evidence.

    References:
        [EQ-MEAS-INT-009]. No mathematical equation is evaluated.

    """
    return ResultEvidence(
        f"{record_id}-evidence",
        method,
        semantic_kind,
        _texts(assumptions, "assumptions"),
        valid_scope,
        "converged",
        {},
        0,
        0.0,
        None,
        _texts(data_ids, "data_ids"),
        data_hash,
        (),
        "",
        ("REF-SCHUIRMANN-1987",),
        _texts(warnings, "warnings"),
    )


@_equation("EQ-MEAS-INT-009")
@_source("REF-SCHUIRMANN-1987", where=None, relation="background")
@_scientific_method(
    "uncertis.interpretation_from_equivalence",
    operation="measurement.data.interpretation_decision",
)
def interpretation_from_equivalence(
    record_id: str,
    objective: ScientificObjective,
    summary: EquivalenceSummary,
    *,
    protocol_id: str,
    analysis_model: str,
    assumptions: Sequence[str],
    valid_scope: str,
    data_ids: Sequence[str],
    data_hash: str = "",
    alternatives: Sequence[str] = (),
    evidential_status: str = "confirmatory",
) -> InterpretationRecord:
    """Build a record whose decision comes from a TOST summary.

    The decision is ``supported`` if the ``1 - 2 alpha`` interval lies inside
    the margins, ``not-supported`` if it lies wholly outside them on one
    side, and ``inconclusive`` otherwise. The two-sided p-value is stored
    only as a number; a warning is added when it exceeds ``alpha`` while
    equivalence fails.

    Args:
        record_id: Identifier of the claim.
        objective: The scientific objective.
        summary: Result of
            :func:`uncertis.measurement.data.interpretation.equivalence_from_summary`.
        protocol_id: Protocol identifier.
        analysis_model: Analysis model in words.
        assumptions: Assumptions of the result, at least one.
        valid_scope: Conditions the result is claimed for.
        data_ids: Identifiers of the data used, at least one.
        data_hash: Digest of those data, or empty text.
        alternatives: Alternative analyses.
        evidential_status: ``"confirmatory"`` or ``"exploratory"``.

    Returns:
        The interpretation record.

    Raises:
        ValueError: If a field of the record is refused.

    Equation:
        [EQ-MEAS-INT-009].

    References:
        [REF-SCHUIRMANN-1987].

    """
    low_m, high_m = summary.lower_margin, summary.upper_margin
    lo, hi = summary.interval
    if summary.equivalent:
        decision = "supported"
    elif hi <= low_m or lo >= high_m:
        decision = "not-supported"
    else:
        decision = "inconclusive"
    warnings = []
    if not summary.equivalent and summary.not_different:
        warnings.append(
            "the two-sided test does not reject a zero difference, but that is "
            "not evidence of equivalence"
        )
    claim = (
        f"Equivalence of {objective.contrast} within ({low_m:.10g}, {high_m:.10g}) "
        f"is {decision.replace('-', ' ')}."
    )
    evidence = _evidence(
        record_id,
        "two one-sided tests (normal)",
        "confidence interval of a difference",
        assumptions,
        valid_scope,
        data_ids,
        data_hash,
        warnings,
    )
    return InterpretationRecord(
        record_id,
        claim,
        objective,
        protocol_id,
        analysis_model,
        summary.difference,
        (lo, hi),
        1.0 - 2.0 * summary.alpha,
        f"equivalent if the {1.0 - 2.0 * summary.alpha:.6g} interval lies "
        f"inside ({low_m:.10g}, {high_m:.10g})",
        decision,
        evidence,
        "physical",
        "",
        "confidence",
        "two-sided",
        "single",
        evidential_status,
        {
            "standard_error": summary.standard_error,
            "lower_margin": low_m,
            "upper_margin": high_m,
            "alpha": summary.alpha,
            "p_lower": summary.p_lower,
            "p_upper": summary.p_upper,
            "p_tost": summary.p_tost,
        },
        summary.p_two_sided,
        "none",
        None,
        _texts(alternatives, "alternatives"),
    )


@_equation("EQ-MEAS-INT-009")
@_source("REF-SCHUIRMANN-1987", where=None, relation="background")
def interpretation_from_noninferiority(
    record_id: str,
    objective: ScientificObjective,
    result: NoninferiorityResult,
    *,
    protocol_id: str,
    analysis_model: str,
    assumptions: Sequence[str],
    valid_scope: str,
    data_ids: Sequence[str],
    data_hash: str = "",
    alternatives: Sequence[str] = (),
    evidential_status: str = "confirmatory",
) -> InterpretationRecord:
    """Build a record whose decision comes from a noninferiority result.

    The decision is ``supported`` if the one-sided bound lies inside the
    margin and ``inconclusive`` otherwise; a failed noninferiority test is
    not evidence of inferiority. The record carries a one-sided interval
    ``(bound, None)`` for higher-is-better and ``(None, bound)`` for
    lower-is-better; the bound must contain the difference, which a
    one-sided bound does.

    Args:
        record_id: Identifier of the claim.
        objective: The scientific objective.
        result: Result of
            :func:`uncertis.measurement.quality_control.unbalanced_studies.noninferiority_test`.
        protocol_id: Protocol identifier.
        analysis_model: Analysis model in words.
        assumptions: Assumptions of the result, at least one.
        valid_scope: Conditions the result is claimed for.
        data_ids: Identifiers of the data used, at least one.
        data_hash: Digest of those data, or empty text.
        alternatives: Alternative analyses.
        evidential_status: ``"confirmatory"`` or ``"exploratory"``.

    Returns:
        The interpretation record.

    Raises:
        ValueError: If a field of the record is refused.

    Equation:
        [EQ-MEAS-INT-009].

    References:
        [REF-SCHUIRMANN-1987].

    """
    higher = result.direction == "higher-is-better"
    decision = "supported" if result.noninferior else "inconclusive"
    sides = "lower-bound" if higher else "upper-bound"
    interval: tuple[float | None, float | None] = (
        (result.bound, None) if higher else (None, result.bound)
    )
    sign = "-" if higher else "+"
    warnings = [
        "rejecting inferiority is not a statement of superiority",
        "the two-sided p-value answers a different question than the "
        "noninferiority test",
    ]
    evidence = _evidence(
        record_id,
        "one-sided noninferiority test",
        "one-sided confidence bound of a difference",
        assumptions,
        valid_scope,
        data_ids,
        data_hash,
        warnings,
    )
    claim = (
        f"Noninferiority of {objective.contrast} at margin {result.margin:.10g} "
        f"is {decision.replace('-', ' ')}."
    )
    return InterpretationRecord(
        record_id,
        claim,
        objective,
        protocol_id,
        analysis_model,
        result.difference,
        interval,
        1.0 - result.alpha,
        f"noninferior if the one-sided {1.0 - result.alpha:.6g} bound lies "
        f"inside {sign}{result.margin:.10g} ({result.direction})",
        decision,
        evidence,
        "physical",
        "",
        "confidence",
        sides,
        "single",
        evidential_status,
        {
            "standard_error": result.standard_error,
            "margin": result.margin,
            "alpha": result.alpha,
            "statistic": result.statistic,
            "bound": result.bound,
            "p_two_sided": result.p_two_sided,
        },
        result.p_value,
        "none",
        None,
        _texts(alternatives, "alternatives"),
    )
