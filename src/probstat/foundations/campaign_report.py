"""Common campaign report and preregistration record for statistical targets.

An integrated study (a campaign) is only auditable when its report says, in
one fixed shape, what the problem was, what was assumed, which derivative
provider, backend, optimizer and linear solver were used, which model and
mesh version, how the random streams descend from a root seed, what budgets
were spent, how numerical failures were handled, how the objective moved,
what residual or KKT evidence the final point carries, how the result is to
be validated and what is still open. This module holds that shape as plain
data:

- :class:`CampaignReport`: the report record, with a canonical JSON form
  (shared with :mod:`probstat.foundations.evidence_records`), a SHA-256
  digest, a human-readable Markdown rendering and a schema check
  (:func:`validate_campaign_report`).
- :class:`Preregistration`: the hypothesis, estimator, sample size rule,
  stopping rule and decision rule of a statistical target, written and
  digested before the run. A report that claims a statistical target carries
  the digest; :func:`check_preregistration` refuses a report whose digest is
  missing, whose record is not supplied, whose record has changed, or whose
  record was written after the run started.
- :func:`campaign_report_from_stored`: an adapter that builds the report
  from the stored JSON of a study under ``benchmarks/results/`` without
  touching the study code. The four integrated cases B1 to B4 store their
  results with the same field names but different value shapes (text where
  another case stores a mapping, ``"1.0"`` where another stores ``1``); the
  adapter normalizes the shapes and keeps the source digest.

The record states what was reported. It does not decide that a result is
correct, and a digest proves only that a text is unchanged, not that it was
written before the run: the order is checked only through the two time
stamps the caller supplies.

Only data is stored: no callable, no pickle. Experimental (unreleased;
ADR-0450).

References:
    [REF-NIST-FIPS-180-4]. Equation [EQ-MEAS-OBS-005].

"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from probstat.foundations.evidence_records import canonical_json, sha256_digest

__all__ = [
    "CAMPAIGN_REPORT_KIND",
    "CAMPAIGN_REPORT_REQUIRED_SECTIONS",
    "CAMPAIGN_REPORT_VERSION",
    "CampaignReport",
    "CampaignReportError",
    "Preregistration",
    "PreregistrationCheck",
    "PreregistrationError",
    "campaign_report_from_stored",
    "check_preregistration",
    "load_stored_campaign_report",
    "validate_campaign_report",
]

CAMPAIGN_REPORT_KIND = "CampaignReport"
"""Kind written into every canonical report."""

CAMPAIGN_REPORT_VERSION = 1
"""Schema version of the report and of the preregistration record."""

_MAPPING_SECTIONS = (
    "problem_definition",
    "units",
    "derivative_provider",
    "backend",
    "optimizer_settings",
    "linear_solver_settings",
    "model_and_mesh_version",
    "seed_lineage",
    "budgets",
    "failure_handling",
    "residual_evidence",
    "validation_plan",
    "studies",
    "timing_seconds",
)
_LIST_SECTIONS = ("assumptions", "unresolved_findings")
CAMPAIGN_REPORT_REQUIRED_SECTIONS = (
    _MAPPING_SECTIONS + _LIST_SECTIONS + ("objective_history",)
)
"""Names of the sections every report carries (possibly with little in them)."""

_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")

# Stored name of a section -> its name in the report.
_STORED_RENAMES = {"kkt_or_residual_evidence": "residual_evidence"}


class CampaignReportError(ValueError):
    """A report or its source does not satisfy the schema.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """


class PreregistrationError(CampaignReportError):
    """A report is refused because its preregistration cannot be relied on.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """


def _text(value: object, name: str) -> str:
    """Return a nonempty text value.

    Args:
        value: The candidate.
        name: Field name for the message.

    Returns:
        The stripped text.

    Raises:
        CampaignReportError: If the value is not nonempty text.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    if not isinstance(value, str) or not value.strip():
        raise CampaignReportError(f"{name} must be nonempty text")
    return value.strip()


def _plain(value: object, name: str) -> Any:
    """Return JSON-plain data equal to ``value`` (tuples become lists).

    Args:
        value: Nested mappings with text keys, sequences, text, numbers,
            booleans and ``None``.
        name: Field name for the message.

    Returns:
        A deep copy made of dictionaries, lists and scalars.

    Raises:
        CampaignReportError: If the value is not plain data or holds a
            non-finite number.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    try:
        return json.loads(canonical_json(value))
    except (TypeError, ValueError) as error:
        raise CampaignReportError(
            f"{name} is not plain finite data: {error}"
        ) from error


def _moment(value: str, name: str) -> datetime:
    """Parse an ISO 8601 time stamp that names its time zone.

    Args:
        value: The text, for example ``"2026-12-05T09:30:00+00:00"``.
        name: Field name for the message.

    Returns:
        The aware time.

    Raises:
        CampaignReportError: If the text is not ISO 8601 or has no offset.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    try:
        moment = datetime.fromisoformat(_text(value, name))
    except ValueError as error:
        raise CampaignReportError(f"{name} is not an ISO 8601 time: {error}") from error
    if moment.tzinfo is None:
        raise CampaignReportError(f"{name} must name its time zone (offset or Z)")
    return moment


@dataclass(frozen=True)
class Preregistration:
    """What a statistical target commits to before the run.

    Every textual field is written in the order the run will follow it; the
    digest of the canonical JSON is what a report cites. Changing any field,
    including a number inside ``parameters``, changes the digest.

    Attributes:
        prereg_id: Identifier of the record.
        hypothesis: The statement under test, or the claim whose coverage or
            error is estimated.
        estimator: The estimator and the statistic it produces.
        sample_size_rule: How the sample size or the number of replications
            was chosen (a power or precision calculation, not a custom).
        stopping_rule: When sampling stops; for optional stopping, the
            anytime-valid procedure and its assumptions.
        decision_rule: How the outcome maps to a conclusion, including the
            threshold and the confidence or miscoverage level.
        parameters: Numbers and seed sets the rules refer to (for example
            replications, nominal level, seeds), as plain data.
        registered_at: ISO 8601 time with offset at which the record was
            written; supplied by the caller (the library reads no clock).

    References:
        [REF-NIST-FIPS-180-4], [EQ-MEAS-OBS-005]. No mathematical equation is
        evaluated.

    """

    prereg_id: str
    hypothesis: str
    estimator: str
    sample_size_rule: str
    stopping_rule: str
    decision_rule: str
    registered_at: str
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate and normalize every field.

        Raises:
            CampaignReportError: If a text is empty, the time has no offset
                or ``parameters`` is not plain finite data.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        for name in (
            "prereg_id",
            "hypothesis",
            "estimator",
            "sample_size_rule",
            "stopping_rule",
            "decision_rule",
        ):
            object.__setattr__(self, name, _text(getattr(self, name), name))
        _moment(self.registered_at, "registered_at")
        if not isinstance(self.parameters, Mapping):
            raise CampaignReportError("parameters must be a mapping")
        object.__setattr__(self, "parameters", _plain(self.parameters, "parameters"))

    def as_dict(self) -> dict[str, Any]:
        """Return the record as plain data with its kind and schema version.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        return {
            "kind": "Preregistration",
            "schema_version": CAMPAIGN_REPORT_VERSION,
            "prereg_id": self.prereg_id,
            "hypothesis": self.hypothesis,
            "estimator": self.estimator,
            "sample_size_rule": self.sample_size_rule,
            "stopping_rule": self.stopping_rule,
            "decision_rule": self.decision_rule,
            "registered_at": self.registered_at,
            "parameters": dict(self.parameters),
        }

    def canonical_json(self) -> str:
        """Return the canonical JSON text.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        return canonical_json(self.as_dict())

    def digest(self) -> str:
        """Return the SHA-256 digest of the canonical JSON.

        References:
            [REF-NIST-FIPS-180-4], [EQ-MEAS-OBS-005]. No mathematical
            equation is evaluated.

        """
        return sha256_digest(self.canonical_json())

    @classmethod
    def from_json(cls, text: str) -> Preregistration:
        """Rebuild the record from canonical JSON.

        Args:
            text: JSON from :meth:`canonical_json`.

        Returns:
            The record.

        Raises:
            CampaignReportError: If the kind or schema version is unknown or
                a field is missing.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        doc = json.loads(text)
        if (
            not isinstance(doc, dict)
            or doc.get("kind") != "Preregistration"
            or doc.get("schema_version") != CAMPAIGN_REPORT_VERSION
        ):
            raise CampaignReportError("not a Preregistration of a known version")
        try:
            return cls(
                doc["prereg_id"],
                doc["hypothesis"],
                doc["estimator"],
                doc["sample_size_rule"],
                doc["stopping_rule"],
                doc["decision_rule"],
                doc["registered_at"],
                doc["parameters"],
            )
        except KeyError as error:
            raise CampaignReportError(f"missing field {error}") from error


@dataclass(frozen=True)
class CampaignReport:
    """The common report of one campaign.

    Attributes:
        case_id: Identifier of the case (for example ``"B1-inverse-diffusion"``).
        title: One-line title.
        profile: The profile or size the run used (for example ``"full"``).
        command: The command that reproduces the stored data.
        problem_definition: Equation, unknowns, data and the question asked.
        units: Parameter and quantity units.
        assumptions: The mathematical assumptions the results rely on.
        derivative_provider: Which derivative route and how it was checked.
        backend: Implementation, interpreter and platform.
        optimizer_settings: Optimizer names, tolerances and iteration caps.
        linear_solver_settings: Linear solver names and tolerances.
        model_and_mesh_version: Model, discretization and version labels.
        seed_lineage: Root seed and the derivation of the child streams.
        budgets: Evaluation, iteration and replication budgets.
        failure_handling: What happens to a refused or non-converged
            evaluation, and how failures are counted.
        objective_history: Objective (and gradient) history, a list or a
            mapping of lists.
        residual_evidence: KKT or residual evidence of the final points.
        validation_plan: How the results are to be validated.
        unresolved_findings: What is still open, one sentence each.
        studies: The study data itself, as stored.
        timing_seconds: Wall times of the parts, as measured by the study.
        source: Where the report came from: ``{"label", "digest",
            "schema_version"}`` of the stored data, or empty.
        claims_statistical_target: Whether the report states a statistical
            target (coverage, error rate, power) and therefore needs a
            preregistration.
        preregistration_digest: Digest of the :class:`Preregistration`, or
            empty text.
        run_started_at: ISO 8601 time with offset at which the run started,
            or empty text when not recorded.

    References:
        [REF-NIST-FIPS-180-4], [EQ-MEAS-OBS-005]. No mathematical equation is
        evaluated.

    """

    case_id: str
    title: str
    command: str
    profile: str = ""
    problem_definition: Mapping[str, Any] = field(default_factory=dict)
    units: Mapping[str, Any] = field(default_factory=dict)
    assumptions: Sequence[str] = ()
    derivative_provider: Mapping[str, Any] = field(default_factory=dict)
    backend: Mapping[str, Any] = field(default_factory=dict)
    optimizer_settings: Mapping[str, Any] = field(default_factory=dict)
    linear_solver_settings: Mapping[str, Any] = field(default_factory=dict)
    model_and_mesh_version: Mapping[str, Any] = field(default_factory=dict)
    seed_lineage: Mapping[str, Any] = field(default_factory=dict)
    budgets: Mapping[str, Any] = field(default_factory=dict)
    failure_handling: Mapping[str, Any] = field(default_factory=dict)
    objective_history: Any = field(default_factory=list)
    residual_evidence: Mapping[str, Any] = field(default_factory=dict)
    validation_plan: Mapping[str, Any] = field(default_factory=dict)
    unresolved_findings: Sequence[str] = ()
    studies: Mapping[str, Any] = field(default_factory=dict)
    timing_seconds: Mapping[str, Any] = field(default_factory=dict)
    source: Mapping[str, Any] = field(default_factory=dict)
    claims_statistical_target: bool = False
    preregistration_digest: str = ""
    run_started_at: str = ""

    def __post_init__(self) -> None:
        """Validate and normalize every field.

        Raises:
            CampaignReportError: If an identifier or the command is empty, a
                section has the wrong shape or holds non-finite data, the
                preregistration digest is malformed, or a report that claims
                a statistical target carries no digest.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        for name in ("case_id", "title", "command"):
            object.__setattr__(self, name, _text(getattr(self, name), name))
        if not isinstance(self.profile, str):
            raise CampaignReportError("profile must be text")
        for name in _MAPPING_SECTIONS + ("source",):
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                raise CampaignReportError(f"{name} must be a mapping")
            object.__setattr__(self, name, _plain(value, name))
        for name in _LIST_SECTIONS:
            value = getattr(self, name)
            if isinstance(value, str) or not isinstance(value, Sequence):
                raise CampaignReportError(f"{name} must be a list of text")
            object.__setattr__(self, name, [_text(item, f"{name}[]") for item in value])
        if not isinstance(self.objective_history, (list, tuple, Mapping)):
            raise CampaignReportError("objective_history must be a list or mapping")
        object.__setattr__(
            self,
            "objective_history",
            _plain(self.objective_history, "objective_history"),
        )
        if not isinstance(self.claims_statistical_target, bool):
            raise CampaignReportError("claims_statistical_target must be a bool")
        if self.preregistration_digest and not _DIGEST.match(
            self.preregistration_digest
        ):
            raise CampaignReportError("preregistration_digest is not a sha256 digest")
        if self.claims_statistical_target and not self.preregistration_digest:
            raise PreregistrationError(
                "a report that claims a statistical target needs the digest of "
                "its preregistration"
            )
        if self.run_started_at:
            _moment(self.run_started_at, "run_started_at")

    def with_preregistration(self, record: Preregistration) -> CampaignReport:
        """Return the report citing ``record`` and claiming its target.

        Args:
            record: The preregistration written before the run.

        Returns:
            A new report with ``claims_statistical_target`` true and the
            digest of ``record``.

        References:
            [REF-NIST-FIPS-180-4], [EQ-MEAS-OBS-005]. No mathematical
            equation is evaluated.

        """
        return replace(
            self,
            claims_statistical_target=True,
            preregistration_digest=record.digest(),
        )

    def as_dict(self) -> dict[str, Any]:
        """Return the report as plain data with its kind and schema version.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        doc: dict[str, Any] = {
            "kind": CAMPAIGN_REPORT_KIND,
            "schema_version": CAMPAIGN_REPORT_VERSION,
            "case_id": self.case_id,
            "title": self.title,
            "profile": self.profile,
            "command": self.command,
            "assumptions": list(self.assumptions),
            "unresolved_findings": list(self.unresolved_findings),
            "objective_history": self.objective_history,
            "source": dict(self.source),
            "claims_statistical_target": self.claims_statistical_target,
            "preregistration_digest": self.preregistration_digest,
            "run_started_at": self.run_started_at,
        }
        for name in _MAPPING_SECTIONS:
            doc[name] = dict(getattr(self, name))
        return doc

    def canonical_json(self) -> str:
        """Return the canonical JSON text.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        return canonical_json(self.as_dict())

    def digest(self) -> str:
        """Return the SHA-256 digest of the canonical JSON.

        References:
            [REF-NIST-FIPS-180-4], [EQ-MEAS-OBS-005]. No mathematical
            equation is evaluated.

        """
        return sha256_digest(self.canonical_json())

    @classmethod
    def from_json(cls, text: str) -> CampaignReport:
        """Rebuild the report from canonical JSON after the schema check.

        Args:
            text: JSON from :meth:`canonical_json`.

        Returns:
            The report.

        Raises:
            CampaignReportError: If the schema check finds a problem.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        doc = json.loads(text)
        problems = validate_campaign_report(doc)
        if problems:
            raise CampaignReportError("; ".join(problems))
        names = {f for f in cls.__dataclass_fields__}
        return cls(**{key: value for key, value in doc.items() if key in names})

    def to_markdown(self) -> str:
        """Return a human-readable rendering of the report.

        Short sections are written out; ``studies`` and ``objective_history``
        are summarized by their keys and sizes (the data is in the JSON).

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        lines = [f"# {self.title}", ""]
        lines += [
            f"- Case: `{self.case_id}`"
            + (f", profile `{self.profile}`" if self.profile else ""),
            f"- Reproduce: `{self.command}`",
            f"- Report digest: `{self.digest()}`",
        ]
        if self.source:
            lines.append(
                f"- Source: `{self.source.get('label', '')}`, "
                f"digest `{self.source.get('digest', '')}`"
            )
        lines.append(
            "- Statistical target: "
            + (
                f"yes, preregistration `{self.preregistration_digest}`"
                if self.claims_statistical_target
                else "no"
            )
        )
        for name in ("assumptions", "unresolved_findings"):
            lines += ["", f"## {name.replace('_', ' ').capitalize()}", ""]
            lines += [f"- {item}" for item in getattr(self, name)] or ["- (none)"]
        for name in _MAPPING_SECTIONS:
            value = getattr(self, name)
            lines += ["", f"## {name.replace('_', ' ').capitalize()}", ""]
            if name == "studies":
                lines += [f"- `{key}`: {_size(item)}" for key, item in value.items()]
            else:
                lines += [f"- `{key}`: {_short(item)}" for key, item in value.items()]
            if not value:
                lines.append("- (empty)")
        history = self.objective_history
        lines += ["", "## Objective history", ""]
        if isinstance(history, Mapping):
            lines += [f"- `{key}`: {_size(item)}" for key, item in history.items()]
        else:
            lines.append(f"- {_size(history)}")
        return "\n".join(lines) + "\n"


def _size(value: object) -> str:
    """Return a short size description of nested plain data.

    Args:
        value: Plain data.

    Returns:
        For example ``"list of 40"`` or ``"mapping with 5 keys"``.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    if isinstance(value, Mapping):
        return f"mapping with {len(value)} keys"
    if isinstance(value, list):
        return f"list of {len(value)}"
    return _short(value)


def _short(value: object, limit: int = 160) -> str:
    """Return text of ``value`` cut to ``limit`` characters.

    Args:
        value: Plain data.
        limit: Maximum length.

    Returns:
        The text, with an ellipsis when cut.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    text = value if isinstance(value, str) else canonical_json(value)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def validate_campaign_report(doc: object) -> tuple[str, ...]:
    """Check a report document against the schema and list every problem.

    The check does not build the record, so it can describe a stored
    document that the constructor would refuse at its first problem.

    Args:
        doc: A parsed JSON document.

    Returns:
        The problems found, empty when the document satisfies the schema.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    if not isinstance(doc, Mapping):
        return ("the report is not an object",)
    problems: list[str] = []
    if doc.get("kind") != CAMPAIGN_REPORT_KIND:
        problems.append(f"kind must be {CAMPAIGN_REPORT_KIND!r}")
    if doc.get("schema_version") != CAMPAIGN_REPORT_VERSION:
        problems.append(f"schema_version must be {CAMPAIGN_REPORT_VERSION}")
    for name in ("case_id", "title", "command"):
        value = doc.get(name)
        if not isinstance(value, str) or not value.strip():
            problems.append(f"{name} must be nonempty text")
    for name in _MAPPING_SECTIONS:
        if name not in doc:
            problems.append(f"section {name} is missing")
        elif not isinstance(doc[name], Mapping):
            problems.append(f"section {name} must be a mapping")
    for name in _LIST_SECTIONS:
        if name not in doc:
            problems.append(f"section {name} is missing")
        elif not isinstance(doc[name], list) or not all(
            isinstance(item, str) and item.strip() for item in doc[name]
        ):
            problems.append(f"section {name} must be a list of nonempty text")
    if "objective_history" not in doc:
        problems.append("section objective_history is missing")
    elif not isinstance(doc["objective_history"], (list, Mapping)):
        problems.append("section objective_history must be a list or mapping")
    seeds = doc.get("seed_lineage")
    if isinstance(seeds, Mapping) and not seeds:
        problems.append("seed_lineage is empty")
    try:
        canonical_json(doc)
    except (TypeError, ValueError) as error:
        problems.append(f"the report is not plain finite data: {error}")
    digest = doc.get("preregistration_digest", "")
    if digest and not (isinstance(digest, str) and _DIGEST.match(digest)):
        problems.append("preregistration_digest is not a sha256 digest")
    if doc.get("claims_statistical_target") and not digest:
        problems.append("a statistical target needs a preregistration digest")
    return tuple(problems)


@dataclass(frozen=True)
class PreregistrationCheck:
    """Outcome of :func:`check_preregistration` when it does not refuse.

    Attributes:
        required: Whether the report claims a statistical target.
        digest: The verified digest, or empty text when none is required and
            none was given.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """

    required: bool
    digest: str


def check_preregistration(
    report: CampaignReport, record: Preregistration | None
) -> PreregistrationCheck:
    """Refuse a report whose preregistration cannot be relied on.

    The report is accepted when it claims no statistical target and cites no
    preregistration, or when the record supplied hashes to the digest it
    cites and was registered no later than the start of the run.

    Args:
        report: The report to check.
        record: The preregistration record, or ``None`` when the caller has
            none.

    Returns:
        The check outcome.

    Raises:
        PreregistrationError: If the report claims a target or cites a digest
            and the digest is missing, the record is not supplied, the digest
            of the record differs from the cited one, or the record was
            registered after ``run_started_at``.

    References:
        [REF-NIST-FIPS-180-4], [EQ-MEAS-OBS-005]. No mathematical equation is
        evaluated.

    """
    cited = report.preregistration_digest
    if report.claims_statistical_target and not cited:
        raise PreregistrationError("the report claims a target and cites no digest")
    if not cited:
        if record is not None:
            raise PreregistrationError(
                "a preregistration was supplied but the report does not cite it"
            )
        return PreregistrationCheck(required=False, digest="")
    if record is None:
        raise PreregistrationError(
            f"the report cites {cited} but the record was not supplied"
        )
    actual = record.digest()
    if actual != cited:
        raise PreregistrationError(
            f"the preregistration changed: the report cites {cited}, "
            f"the record hashes to {actual}"
        )
    if report.run_started_at:
        written = _moment(record.registered_at, "registered_at")
        started = _moment(report.run_started_at, "run_started_at")
        if written > started:
            raise PreregistrationError(
                "the preregistration was registered after the run started"
            )
    return PreregistrationCheck(
        required=report.claims_statistical_target, digest=actual
    )


def _normalize_section(value: object) -> object:
    """Give a stored section the shape of the report.

    Args:
        value: The stored value (text, list or mapping).

    Returns:
        A mapping: text becomes ``{"description": text}``, a list becomes
        ``{"items": list}``, a mapping is kept.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    if isinstance(value, str):
        return {"description": value}
    if isinstance(value, (list, tuple)):
        return {"items": list(value)}
    return value


def campaign_report_from_stored(
    stored: Mapping[str, Any],
    *,
    source_label: str,
    case_id: str | None = None,
) -> CampaignReport:
    """Build the report from the stored JSON of a study.

    The stored document must carry every section by its stored name
    (``kkt_or_residual_evidence`` is the stored name of ``residual_evidence``).
    Text or lists stored where the report wants a mapping are wrapped (see
    :func:`_normalize_section`); nothing else is changed, so every stored
    number is carried unchanged. The digest of the stored document is
    recorded in ``source``. A stored document has no preregistration, so the
    report claims no statistical target; add one with
    :meth:`CampaignReport.with_preregistration` where a study has it.

    Args:
        stored: The parsed JSON of a result file.
        source_label: Name of the stored file, for ``source``.
        case_id: Overrides the stored ``case`` identifier.

    Returns:
        The report.

    Raises:
        CampaignReportError: If a section is missing or the data is not
            plain finite data.

    References:
        [REF-NIST-FIPS-180-4], [EQ-MEAS-OBS-005]. No mathematical equation is
        evaluated.

    """
    doc: dict[str, Any] = {}
    for key, value in stored.items():
        doc[_STORED_RENAMES.get(key, key)] = value
    needed = ("case", "command", *CAMPAIGN_REPORT_REQUIRED_SECTIONS)
    missing = [name for name in needed if name not in doc]
    if missing:
        raise CampaignReportError(
            f"the stored document lacks: {', '.join(sorted(missing))}"
        )
    sections: dict[str, Any] = {
        name: _normalize_section(doc[name]) for name in _MAPPING_SECTIONS
    }
    try:
        source_digest = sha256_digest(canonical_json(stored))
    except (TypeError, ValueError) as error:
        raise CampaignReportError(f"the stored data is not plain: {error}") from error
    identifier = case_id if case_id is not None else str(doc["case"])
    return CampaignReport(
        case_id=identifier,
        title=str(doc.get("title") or identifier),
        command=str(doc["command"]),
        profile=str(doc.get("profile", "")),
        assumptions=doc["assumptions"],
        unresolved_findings=doc["unresolved_findings"],
        objective_history=doc["objective_history"],
        source={
            "label": source_label,
            "digest": source_digest,
            "schema_version": str(doc.get("schema_version", "")),
        },
        **sections,
    )


def load_stored_campaign_report(
    path: str | Path, *, case_id: str | None = None
) -> CampaignReport:
    """Read a stored result file and build its report.

    Args:
        path: A JSON file under ``benchmarks/results/``.
        case_id: Overrides the stored case identifier.

    Returns:
        The report, whose ``source`` names the file by its base name.

    Raises:
        CampaignReportError: As :func:`campaign_report_from_stored`.
        OSError: If the file cannot be read.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    file = Path(path)
    stored = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(stored, Mapping):
        raise CampaignReportError("the stored document is not an object")
    return campaign_report_from_stored(stored, source_label=file.name, case_id=case_id)
