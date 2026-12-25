"""Experiment campaign: staged measurement work as an append-only record.

An :class:`ExperimentCampaign` carries one measurement objective through the
stages of a laboratory campaign: feasibility, protocol, run plan, data,
quality review, calibration and inference, validation, a conformity decision,
a recommendation for the next measurement, and closure. Every stage is one
method; every call appends one hash-chained event to the campaign record, and
all derived state (plans, data, roles, fits, counts) is replayed from that
event list, so a campaign saved as JSON resumes to the same state or refuses.

Rules the class enforces:

- Records are append-only. A completed plan or a raw observation is never
  changed; a correction is a new event (an amendment, a reclassification).
- A stage is blocked only by invalid inputs (an undeclared column, a run that
  no plan issued, a plan above the budget). An unfavourable result (a failed
  held-out check, a confounded design, an expired certificate under the
  ``"flag"`` policy, an inconclusive decision) is recorded and the campaign
  goes on; the report carries it.
- A run held out for validation is not used for calibration. Using it needs
  an explicit reclassification, which keeps the history, discards the results
  that depended on it and requests a new validation on independent runs.
- A plan is reported as performed only for the runs whose data were
  ingested; physical execution and approvals stay with people (``approved_by``
  is a name supplied by the caller, never inferred).

Persistence is schema-versioned, deterministic JSON (sorted keys, SHA-256 of
the configuration and of the evidence, and a hash chain over the events) plus
Markdown. A model is stored as a registered identifier and version, never as
code.

Main entry points:
    ``ExperimentCampaign``: the staged campaign and its record.
    ``CampaignState``: the states and :data:`TRANSITIONS`, the allowed moves.
    ``ModelRegistry`` and ``ModelReference``: models by identifier and version.
    ``QCPolicy``: the quality policy declared before the data are reviewed.

Two stages sit beside the frequentist ones: ``infer_bayesian`` (a
normal-inverse-gamma posterior of the calibration line with the prior written
into the event) and ``search_design`` (a ranking of candidate next calibration
levels by information gain or by the posterior variance of a goal). Both are
recomputed from their stored inputs when a record is resumed.

References:
    [REF-JCGM-100-2008], [REF-JCGM-106-2012], [REF-MONTGOMERY-2017],
    [REF-UNCERTIS-REPORTING], [REF-GELMAN-ETAL-2013],
    [REF-CHALONER-VERDINELLI-1995].

"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Any, NoReturn, cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core import resolve_stream
from uncertis.core._checks import finite_entries
from uncertis.engineering.risk import (
    decide_conformity,
    effective_noise_variance,
    normal_value_of_information,
)
from uncertis.measurement import (
    CsvFormat,
    DatasetManifest,
    IndicationRecord,
    JsonlFormat,
    ResourceLimits,
    StraightLineFit,
    TraceabilityGraph,
    holdout_check,
    ols_line,
    read_indications_csv,
    york_line,
)
from uncertis.measurement.design import (
    MeasurementAwareDesignProblem,
    goal_oriented_variance,
    linear_gaussian_information_gain,
    randomized_run_order,
    shared_bias_sample_size,
    shared_offset_information_gain,
    standard_run_order,
)
from uncertis.numerics.linalg import inverse_spd
from uncertis.stats.inference import (
    NormalInverseGamma,
    condition_linear_normal_inverse_gamma,
)
from uncertis.uq import SourceGraph, json_safe
from uncertis.workflow.campaign_data import (
    ManifestIngestError,
    check_dataset_record,
    indication_text,
    prepare_manifest_batch,
)
from uncertis.workflow.measurement_report import round_to_uncertainty

# a file-format identifier, kept from before the rename (ADR-0451)
SCHEMA_VERSION = "uncertis.campaign/1"

_RECORD_FIELDS = (
    "schema_version",
    "config",
    "config_sha256",
    "state",
    "evidence_sha256",
    "head_sha256",
    "events",
)
_EVENT_FIELDS = (
    "sequence",
    "kind",
    "state_before",
    "state_after",
    "payload",
    "previous_sha256",
    "event_sha256",
)
"""Schema identifier written to every saved record."""

_GENESIS = "0" * 64


class CampaignState(StrEnum):
    """States of a campaign.

    References:
        [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

    """

    DRAFT = "draft"
    FEASIBILITY_ASSESSED = "feasibility assessed"
    PROTOCOL_REGISTERED = "protocol registered"
    PLAN_ISSUED = "plan issued"
    DATA_INGESTED = "data ingested"
    QC_REVIEWED = "qc reviewed"
    INFERENCE_COMPLETE = "inference complete"
    VALIDATION_EVALUATED = "validation evaluated"
    DECISION_RECORDED = "decision recorded"
    NEXT_PLAN_PROPOSED = "next plan proposed"
    CLOSED = "closed"
    FAILED = "failed"
    INCOMPLETE = "incomplete"
    ABORTED = "aborted"


_S = CampaignState

TRANSITIONS: Mapping[CampaignState, frozenset[CampaignState]] = {
    _S.DRAFT: frozenset({_S.FEASIBILITY_ASSESSED, _S.ABORTED}),
    _S.FEASIBILITY_ASSESSED: frozenset({_S.PROTOCOL_REGISTERED, _S.ABORTED}),
    _S.PROTOCOL_REGISTERED: frozenset(
        {_S.PLAN_ISSUED, _S.PROTOCOL_REGISTERED, _S.ABORTED}
    ),
    _S.PLAN_ISSUED: frozenset(
        {
            _S.DATA_INGESTED,
            _S.INCOMPLETE,
            _S.FAILED,
            _S.PROTOCOL_REGISTERED,
            _S.ABORTED,
        }
    ),
    _S.DATA_INGESTED: frozenset(
        {
            _S.DATA_INGESTED,
            _S.QC_REVIEWED,
            _S.INCOMPLETE,
            _S.FAILED,
            _S.PROTOCOL_REGISTERED,
            _S.ABORTED,
        }
    ),
    _S.QC_REVIEWED: frozenset(
        {
            _S.QC_REVIEWED,
            _S.INFERENCE_COMPLETE,
            _S.FAILED,
            _S.PROTOCOL_REGISTERED,
            _S.ABORTED,
        }
    ),
    _S.INFERENCE_COMPLETE: frozenset(
        {
            _S.INFERENCE_COMPLETE,
            _S.VALIDATION_EVALUATED,
            _S.QC_REVIEWED,
            _S.FAILED,
            _S.ABORTED,
        }
    ),
    _S.VALIDATION_EVALUATED: frozenset(
        {
            _S.VALIDATION_EVALUATED,
            _S.DECISION_RECORDED,
            _S.QC_REVIEWED,
            _S.FAILED,
            _S.ABORTED,
        }
    ),
    _S.DECISION_RECORDED: frozenset(
        {_S.NEXT_PLAN_PROPOSED, _S.CLOSED, _S.QC_REVIEWED, _S.ABORTED}
    ),
    _S.NEXT_PLAN_PROPOSED: frozenset(
        {_S.PLAN_ISSUED, _S.PROTOCOL_REGISTERED, _S.CLOSED, _S.ABORTED}
    ),
    _S.FAILED: frozenset(
        {
            _S.PLAN_ISSUED,
            _S.DATA_INGESTED,
            _S.QC_REVIEWED,
            _S.INFERENCE_COMPLETE,
            _S.VALIDATION_EVALUATED,
            _S.PROTOCOL_REGISTERED,
            _S.CLOSED,
            _S.ABORTED,
        }
    ),
    _S.INCOMPLETE: frozenset(
        {_S.DATA_INGESTED, _S.PROTOCOL_REGISTERED, _S.CLOSED, _S.ABORTED}
    ),
    _S.CLOSED: frozenset(),
    _S.ABORTED: frozenset(),
}
"""Allowed state changes; a state may list itself for repeatable stages."""

TERMINAL_STATES = frozenset({_S.CLOSED, _S.ABORTED})
"""States that end a campaign."""


class CampaignError(Exception):
    """Base class of campaign errors.

    References:
        [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

    """


class CampaignTransitionError(CampaignError):
    """A call is not allowed in the current state.

    References:
        [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

    """


class CampaignInputError(CampaignError, ValueError):
    """A stage input is invalid; the refusal is recorded as a ``blocked`` event.

    References:
        [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

    """


class CampaignBudgetError(CampaignInputError):
    """A plan or charge would exceed the declared budget.

    References:
        [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

    """


class CampaignIntegrityError(CampaignError):
    """A saved record fails its schema, hash or replay check.

    References:
        [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

    """


@_source(
    "REF-UNCERTIS-REPORTING",
    where="docs/references.md#ref-uncertis-reporting",
    relation="background",
)
def canonical_json(value: object) -> str:
    """Return compact JSON with sorted keys, the text that is hashed.

    Args:
        value: Any structure accepted by :func:`uncertis.uq.json_safe`.

    Returns:
        Canonical text; non-finite numbers are written as strings.

    References:
        [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

    """
    return json.dumps(
        json_safe(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    )


@_source(
    "REF-UNCERTIS-REPORTING",
    where="docs/references.md#ref-uncertis-reporting",
    relation="background",
)
def sha256_text(text: str) -> str:
    """Return the SHA-256 digest of UTF-8 text.

    Args:
        text: Text to hash.

    Returns:
        Hexadecimal digest.

    References:
        [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@_source(
    "REF-UNCERTIS-REPORTING",
    where="docs/references.md#ref-uncertis-reporting",
    relation="background",
)
def _refuse_other_fields(
    mapping: Mapping[str, Any], fields: tuple[str, ...], what: str
) -> None:
    """Refuse a saved mapping with unknown or missing fields.

    Fields outside the saved schema are not covered by any hash, so they are
    refused instead of being ignored.

    Args:
        mapping: Parsed saved mapping.
        fields: The complete set of field names the schema defines.
        what: Description of the mapping for the message.

    Raises:
        CampaignIntegrityError: If a field is unknown or missing.

    References:
        [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

    """
    if not isinstance(mapping, Mapping):
        raise CampaignIntegrityError(f"malformed {what}: not a mapping")
    unknown = sorted(str(name) for name in mapping if name not in fields)
    if unknown:
        raise CampaignIntegrityError(f"unknown field(s) {unknown} in {what}")
    missing = [name for name in fields if name not in mapping]
    if missing:
        raise CampaignIntegrityError(f"missing field(s) {missing} in {what}")


@dataclass(frozen=True)
class ModelReference:
    """A model named by identifier and version.

    Args:
        identifier: Registered identifier.
        version: Registered version text.
        description: Free text.

    References:
        [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

    """

    identifier: str
    version: str
    description: str = ""

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def to_dict(self) -> dict[str, str]:
        """Return the reference as a JSON-safe mapping.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        return {
            "identifier": self.identifier,
            "version": self.version,
            "description": self.description,
        }


class ModelRegistry:
    """Callables by identifier and version; only the names are ever saved.

    References:
        [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

    """

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def __init__(self) -> None:
        """Create an empty registry.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        self._models: dict[tuple[str, str], Callable[..., object]] = {}

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def register(
        self,
        identifier: str,
        version: str,
        model: Callable[..., object],
        description: str = "",
    ) -> ModelReference:
        """Register a callable under an identifier and version.

        Args:
            identifier: Non-empty identifier.
            version: Non-empty version text.
            model: The callable.
            description: Free text.

        Returns:
            The reference to store in a campaign.

        Raises:
            ValueError: If the name is empty or already registered.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        if not identifier.strip() or not version.strip():
            raise ValueError("identifier and version must be non-empty")
        key = (identifier, version)
        if key in self._models:
            raise ValueError(f"{identifier} {version} is already registered")
        self._models[key] = model
        return ModelReference(identifier, version, description)

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def __contains__(self, reference: object) -> bool:
        """Return whether a reference resolves.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        return (
            isinstance(reference, ModelReference)
            and (reference.identifier, reference.version) in self._models
        )

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def resolve(self, reference: ModelReference) -> Callable[..., object]:
        """Return the callable of a reference.

        Args:
            reference: Identifier and version.

        Returns:
            The registered callable.

        Raises:
            KeyError: If the reference is not registered.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        try:
            return self._models[(reference.identifier, reference.version)]
        except KeyError:
            raise KeyError(
                f"model {reference.identifier} {reference.version} is not registered"
            ) from None


@dataclass(frozen=True)
class CampaignBudget:
    """Declared limits of a campaign.

    Args:
        cost: Total cost limit (planned or incurred), or ``None``.
        evaluations: Limit on charged model evaluations, or ``None``.

    References:
        [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

    """

    cost: float | None = None
    evaluations: int | None = None


@dataclass(frozen=True)
class QCPolicy:
    """Quality policy, declared before the data are reviewed.

    Args:
        min_complete_fraction: Fraction of records that must be usable for
            the review to pass.
        max_abs_order_correlation: Largest ``|corr(position, level)|`` of a
            plan before it is flagged as confounded with time.
        certificate_policy: ``"flag"`` records an inapplicable certificate
            and goes on; ``"block"`` refuses the review.

    References:
        [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

    """

    min_complete_fraction: float = 0.9
    max_abs_order_correlation: float = 0.5
    certificate_policy: str = "flag"


@dataclass(frozen=True)
class CampaignEvent:
    """One entry of the append-only record.

    Args:
        sequence: Position in the record, from zero.
        kind: Event kind such as ``"plan"`` or ``"calibrate"``.
        state_before: State before the event.
        state_after: State after the event.
        payload: JSON-safe content (treat as read-only).
        previous_sha256: Hash of the previous event (zeros for the first).
        event_sha256: Hash over this event's fields and ``previous_sha256``.

    References:
        [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

    """

    sequence: int
    kind: str
    state_before: str
    state_after: str
    payload: Mapping[str, Any]
    previous_sha256: str
    event_sha256: str

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def to_dict(self) -> dict[str, Any]:
        """Return the event as a JSON-safe mapping.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        return {
            "sequence": self.sequence,
            "kind": self.kind,
            "state_before": self.state_before,
            "state_after": self.state_after,
            "payload": self.payload,
            "previous_sha256": self.previous_sha256,
            "event_sha256": self.event_sha256,
        }


@_source(
    "REF-UNCERTIS-REPORTING",
    where="docs/references.md#ref-uncertis-reporting",
    relation="background",
)
def _event_hash(
    sequence: int,
    kind: str,
    before: str,
    after: str,
    payload: Mapping[str, Any],
    previous: str,
) -> str:
    """Return the hash of an event's fields.

    Args:
        sequence: Event position.
        kind: Event kind.
        before: State before.
        after: State after.
        payload: Event content.
        previous: Hash of the previous event.

    Returns:
        Hexadecimal digest.

    References:
        [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

    """
    return sha256_text(
        canonical_json(
            {
                "sequence": sequence,
                "kind": kind,
                "before": before,
                "after": after,
                "payload": payload,
                "previous": previous,
            }
        )
    )


@dataclass(frozen=True)
class Observation:
    """One raw record with the extra columns of its file.

    Args:
        batch_id: Batch the record came with.
        record: The imported indication record (never altered).
        extras: Every column of the file as text, for example ``session``.

    References:
        [REF-JCGM-200-2012]. No mathematical equation is evaluated.

    """

    batch_id: str
    record: IndicationRecord
    extras: Mapping[str, str]


@dataclass(frozen=True)
class CampaignLedger:
    """Counts and costs derived from the record.

    Args:
        runs_planned: Runs of all plans of the current protocol version.
        runs_performed: Distinct runs with ingested data.
        independent_units: Distinct independent units in the data.
        planned_cost: Planned cost of those plans.
        actual_cost: Cost recorded at ingestion and by charges.
        committed_cost: Actual cost plus the planned cost of runs not yet
            performed.
        remaining_cost: Budget cost limit minus committed, or ``None``.
        evaluations: Charged model evaluations.
        failed_attempts: Number of failure events.
        blocked_attempts: Number of refusals for invalid inputs.
        child_seeds: Seed of every named child stream used.

    References:
        [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

    """

    runs_planned: int
    runs_performed: int
    independent_units: int
    planned_cost: float
    actual_cost: float
    committed_cost: float
    remaining_cost: float | None
    evaluations: int
    failed_attempts: int
    blocked_attempts: int
    child_seeds: Mapping[str, int] = field(default_factory=dict)


@_equation("EQ-MEAS-CAL-001")
@_source("REF-JCGM-100-2008", where="Section H.3", relation="background")
def _fit_from_dict(data: Mapping[str, Any]) -> StraightLineFit:
    """Rebuild a fit from its stored coefficients.

    The centred description of the line (``centre``, ``centred_intercept``
    and ``centred_covariance``) is read when the mapping holds it. A record
    written before those keys existed gives a fit without them, whose
    inverse prediction far from zero is refused as it was.

    Args:
        data: The ``fit`` mapping of a ``calibrate`` event.

    Returns:
        The fit.

    References:
        [EQ-MEAS-CAL-001], [REF-JCGM-100-2008].

    """

    def matrix(rows: Any) -> Any:
        """Return a 2 by 2 tuple matrix, or ``None``.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        if rows is None:
            return None
        return (tuple(rows[0]), tuple(rows[1]))

    return StraightLineFit(
        data["method"],
        data["slope"],
        data["intercept"],
        matrix(data["covariance"]),
        data["standard_error_convention"],
        data["objective"],
        data["dof"],
        matrix(data["scaled_covariance"]),
        data["iterations"],
        data["converged"],
        data["n"],
        data.get("centre"),
        data.get("centred_intercept"),
        matrix(data.get("centred_covariance")),
    )


@_equation("EQ-MEAS-CAL-001")
@_source("REF-JCGM-100-2008", where="Section H.3", relation="background")
def _fit_to_dict(fit: StraightLineFit) -> dict[str, Any]:
    """Return a fit as a JSON-safe mapping at full precision.

    The coefficients at zero alone do not determine the line to working
    precision when the references lie far from zero, so the abscissa near
    the references, the value of the line there and their covariance are
    stored with them.

    Args:
        fit: Calibration line.

    Returns:
        The coefficients, covariance and convention, and the centred
        description of the line.

    References:
        [EQ-MEAS-CAL-001], [REF-JCGM-100-2008].

    """
    return {
        "method": fit.method,
        "slope": fit.slope,
        "intercept": fit.intercept,
        "covariance": None
        if fit.covariance is None
        else [list(r) for r in fit.covariance],
        "standard_error_convention": fit.standard_error_convention,
        "objective": fit.objective,
        "dof": fit.dof,
        "scaled_covariance": (
            None
            if fit.scaled_covariance is None
            else [list(r) for r in fit.scaled_covariance]
        ),
        "iterations": fit.iterations,
        "converged": fit.converged,
        "n": fit.n,
        "u_slope": fit.u_slope,
        "u_intercept": fit.u_intercept,
        "centre": fit.centre,
        "centred_intercept": fit.centred_intercept,
        "centred_covariance": (
            None
            if fit.centred_covariance is None
            else [list(r) for r in fit.centred_covariance]
        ),
    }


class ExperimentCampaign:
    """One measurement objective carried through staged, recorded work.

    Args:
        name: Campaign name.
        objective: JSON-safe description (estimand, target uncertainty, ...).
        seed: Root seed; every random step uses a named child seed.
        budget: Cost and evaluation limits.
        constraints: Approved constraints; ``"reference_range"`` (low, high)
            limits reference levels and ``"max_runs"`` limits a plan's runs.
        models: Model references by role (for example ``"physical"``).
        unit: Unit symbol of the indications.
        reference_unit: Unit symbol of the reference values.
        sources: Measurement source graph of the observation model.
        synthetic: Whether every number is synthetic (it is then labelled so
            in the report).
        registry: Optional registry used to check ``models``.

    Raises:
        CampaignInputError: If a model is not in the given registry.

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
        sources: SourceGraph | None = None,
        synthetic: bool = False,
        registry: ModelRegistry | None = None,
    ) -> None:
        """Create a campaign in the draft state.

        References:
            [REF-JCGM-100-2008], [REF-UNCERTIS-REPORTING].

        """
        if not name.strip():
            raise ValueError("name must be non-empty")
        resolve_stream(seed)
        self.registry = registry
        self._models = dict(models or {})
        if registry is not None:
            for role, reference in self._models.items():
                if reference not in registry:
                    raise CampaignInputError(
                        f"model {role}: {reference.identifier} {reference.version} "
                        "is not registered"
                    )
        self._sources = sources
        finite_entries(objective.values(), "objective")
        finite_entries((constraints or {}).values(), "constraints")
        self._config = cast(
            dict[str, Any],
            json_safe(
                {
                    "name": name,
                    "objective": dict(objective),
                    "seed": seed,
                    "budget": {
                        "cost": None if budget is None else budget.cost,
                        "evaluations": None if budget is None else budget.evaluations,
                    },
                    "constraints": dict(constraints or {}),
                    "models": {k: v.to_dict() for k, v in sorted(self._models.items())},
                    "unit": unit,
                    "reference_unit": reference_unit,
                    "sources": None if sources is None else sources.to_dict(),
                    "synthetic": synthetic,
                }
            ),
        )
        self.config_sha256 = sha256_text(canonical_json(self._config))
        self._state = CampaignState.DRAFT
        self._events: list[CampaignEvent] = []
        self._reset_derived()
        self._commit(
            "created",
            {"config_sha256": self.config_sha256, "schema": SCHEMA_VERSION},
            CampaignState.DRAFT,
        )

    # ------------------------------------------------------------ derived

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def _reset_derived(self) -> None:
        """Clear every piece of state that is replayed from the events.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        self._feasibility: dict[str, Any] | None = None
        self._protocols: list[dict[str, Any]] = []
        self._plans: dict[str, dict[str, Any]] = {}
        self._observations: list[Observation] = []
        self._batches: list[dict[str, Any]] = []
        self._performed: dict[str, str] = {}
        self._units: set[str] = set()
        self._roles: dict[str, str] = {}
        self._reclassified: set[str] = set()
        self._pending_validation = 0
        self._qc: dict[str, Any] | None = None
        self._fits: dict[str, dict[str, Any]] = {}
        self._primary: str | None = None
        self._inferences: list[dict[str, Any]] = []
        self._bayes: list[dict[str, Any]] = []
        self._searches: list[dict[str, Any]] = []
        self._validation: dict[str, Any] | None = None
        self._conformity: dict[str, Any] | None = None
        self._decisions: list[dict[str, Any]] = []
        self._proposals: list[dict[str, Any]] = []
        self._actual_cost = 0.0
        self._evaluations = 0
        self._failed = 0
        self._blocked = 0
        self._failed_from: CampaignState | None = None
        self._seeds: dict[str, int] = {}
        self._closing: dict[str, Any] | None = None
        self._history: list[dict[str, Any]] = []

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def _apply(self, event: CampaignEvent) -> None:
        """Update the derived state from one event (live and on resume).

        Args:
            event: The event just appended or replayed.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        kind, p = event.kind, dict(event.payload)
        self._state = CampaignState(event.state_after)
        if "seed_label" in p:
            self._seeds[str(p["seed_label"])] = int(p["seed"])
        if kind == "feasibility":
            self._feasibility = p
        elif kind in ("protocol", "amend"):
            self._protocols.append(p)
        elif kind == "plan":
            self._plans[p["plan_id"]] = p
        elif kind == "ingest":
            self._apply_ingest(p)
        elif kind == "qc":
            self._qc = p
        elif kind == "calibrate":
            self._fits[p["method"]] = p
            if p["primary"]:
                self._primary = p["method"]
        elif kind == "infer":
            self._inferences.append(p)
        elif kind == "bayes":
            self._bayes.append(p)
        elif kind == "design_search":
            self._searches.append(p)
        elif kind == "validate":
            self._validation = p
            self._pending_validation = 0
        elif kind == "conformity":
            self._conformity = p
        elif kind == "decision":
            self._decisions.append(p)
        elif kind == "proposal":
            self._proposals.append(p)
        elif kind == "reclassify":
            for run_id in p["run_ids"]:
                self._roles[run_id] = p["to"]
                self._reclassified.add(run_id)
            self._fits.clear()
            self._primary = None
            self._inferences.clear()
            self._bayes.clear()
            self._searches.clear()
            self._validation = None
            self._conformity = None
            self._pending_validation += 1
        elif kind == "charge":
            self._actual_cost += float(p["cost"])
            self._evaluations += int(p["evaluations"])
        elif kind == "fail":
            self._failed += 1
            self._failed_from = CampaignState(event.state_before)
        elif kind == "blocked":
            self._blocked += 1
        elif kind in ("close", "abort"):
            self._closing = p | {"kind": kind}
        self._history.append(
            {
                "sequence": event.sequence,
                "kind": kind,
                "to": event.state_after,
                "summary": p.get("summary", ""),
            }
        )

    @_source("REF-JCGM-200-2012", where=None, relation="background")
    def _apply_ingest(self, p: Mapping[str, Any]) -> None:
        """Record the observations, roles, units and cost of one batch.

        Args:
            p: Payload of an ``ingest`` event.

        References:
            [REF-JCGM-200-2012]. No mathematical equation is evaluated.

        """
        text = indication_text(p)
        table = read_indications_csv(text, source=p["batch_id"])
        rows = list(csv.DictReader(io.StringIO(text)))
        for record, row in zip(table.records, rows, strict=True):
            self._observations.append(Observation(p["batch_id"], record, dict(row)))
            self._performed[record.run_id] = p["plan_id"]
        self._batches.append(
            {k: v for k, v in p.items() if k != "raw_csv"} | {"n_records": len(rows)}
        )
        for run_id, role in p["roles"].items():
            self._roles[run_id] = role
        self._units.update(p["units"].values())
        self._actual_cost += float(p["cost"])

    # ----------------------------------------------------------- plumbing

    @property
    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def state(self) -> CampaignState:
        """Return the current state.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        return self._state

    @property
    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def events(self) -> tuple[CampaignEvent, ...]:
        """Return the append-only record.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        return tuple(self._events)

    @property
    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def head_sha256(self) -> str:
        """Return the hash of the last event.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        return self._events[-1].event_sha256

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def model(self, role: str) -> Callable[..., object]:
        """Return the callable registered for a model role.

        Args:
            role: Role given at construction.

        Returns:
            The registered callable.

        Raises:
            CampaignInputError: If there is no registry or the role is
                unknown.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        if self.registry is None or role not in self._models:
            raise CampaignInputError(f"model {role!r} cannot be resolved")
        return self.registry.resolve(self._models[role])

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def _commit(
        self,
        kind: str,
        payload: Mapping[str, Any],
        target: CampaignState | None = None,
    ) -> CampaignEvent:
        """Append one event and apply it.

        Args:
            kind: Event kind.
            payload: Event content (made JSON-safe and detached).
            target: State after the event; ``None`` keeps the state without
                a transition check (ledger events).

        Returns:
            The event.

        Raises:
            CampaignTransitionError: If the move is not in
                :data:`TRANSITIONS`.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        before = self._state
        after = before if target is None else target
        if (
            target is not None
            and kind != "created"
            and after not in TRANSITIONS[before]
        ):
            raise CampaignTransitionError(
                f"{before.value} -> {after.value} is not allowed"
            )
        clean = json.loads(canonical_json(payload))
        previous = self._events[-1].event_sha256 if self._events else _GENESIS
        sequence = len(self._events)
        digest = _event_hash(sequence, kind, before.value, after.value, clean, previous)
        event = CampaignEvent(
            sequence, kind, before.value, after.value, clean, previous, digest
        )
        self._events.append(event)
        self._apply(event)
        return event

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def _require(self, kind: str, allowed: Sequence[CampaignState]) -> None:
        """Refuse a call that the current state does not allow.

        Args:
            kind: Name of the attempted stage.
            allowed: States that allow it.

        Raises:
            CampaignTransitionError: If the state is not allowed.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        if self._state not in allowed:
            raise CampaignTransitionError(
                f"{kind} is not allowed in state {self._state.value!r}"
            )

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def _block(self, attempted: str, reason: str, *, budget: bool = False) -> NoReturn:
        """Record a refusal for an invalid input and raise.

        Args:
            attempted: Stage that was refused.
            reason: Why its inputs are invalid.
            budget: Raise the budget subclass.

        Raises:
            CampaignInputError: Always (``CampaignBudgetError`` for a budget
                refusal).

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        self._commit(
            "blocked",
            {
                "attempted": attempted,
                "reason": reason,
                "summary": f"{attempted}: {reason}",
            },
        )
        raise (CampaignBudgetError if budget else CampaignInputError)(reason)

    @_source("REF-STEELE-LEA-FLOOD-2014", where=None, relation="background")
    def child_seed(self, label: str) -> int:
        """Return the seed of the named child stream of the root seed.

        Args:
            label: Name of the step; the same label always gives the same
                seed.

        Returns:
            The 64-bit child seed.

        References:
            [REF-STEELE-LEA-FLOOD-2014]. No mathematical equation is
            evaluated.

        """
        return resolve_stream(int(self._config["seed"])).child("campaign", label).seed

    # ---------------------------------------------------------- the ledger

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def ledger(self) -> CampaignLedger:
        """Return the counts and costs derived from the record.

        Returns:
            The ledger.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        current = self._current_version()
        plans = [p for p in self._plans.values() if p["protocol_version"] == current]
        planned = math.fsum(p["planned_cost"] for p in plans)
        unperformed = math.fsum(
            p["cost_per_run"]
            * sum(1 for r in p["runs"] if r["run_id"] not in self._performed)
            for p in plans
        )
        committed = self._actual_cost + unperformed
        limit = self._config["budget"]["cost"]
        return CampaignLedger(
            runs_planned=sum(len(p["runs"]) for p in plans),
            runs_performed=len(self._performed),
            independent_units=len(self._units),
            planned_cost=planned,
            actual_cost=self._actual_cost,
            committed_cost=committed,
            remaining_cost=None if limit is None else float(limit) - committed,
            evaluations=self._evaluations,
            failed_attempts=self._failed,
            blocked_attempts=self._blocked,
            child_seeds=dict(self._seeds),
        )

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def _current_version(self) -> int:
        """Return the number of the current protocol version (0 before one).

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        return int(self._protocols[-1]["version"]) if self._protocols else 0

    @_source("REF-MONTGOMERY-2017", where=None, relation="background")
    def plans(self) -> tuple[Mapping[str, Any], ...]:
        """Return every issued plan, superseded ones included.

        References:
            [REF-MONTGOMERY-2017]. No mathematical equation is evaluated.

        """
        return tuple(self._plans.values())

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def plan_status(self, plan_id: str) -> str:
        """Return whether a plan was performed, judged by ingested data only.

        Args:
            plan_id: Identifier of an issued plan.

        Returns:
            ``"performed"`` (data for every planned run), ``"partially
            performed"`` or ``"not performed"``.

        Raises:
            KeyError: If the plan is unknown.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        runs = [r["run_id"] for r in self._plans[plan_id]["runs"]]
        done = sum(1 for r in runs if self._performed.get(r) == plan_id)
        if done == 0:
            return "not performed"
        return "performed" if done == len(runs) else "partially performed"

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def run_role(self, run_id: str) -> str | None:
        """Return the current role of an ingested run.

        Args:
            run_id: Run identifier.

        Returns:
            ``"calibration"``, ``"validation"``, or ``None`` if not ingested.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        return self._roles.get(run_id)

    @property
    @_source("REF-JCGM-200-2012", where=None, relation="background")
    def observations(self) -> tuple[Observation, ...]:
        """Return every ingested record, in ingestion order.

        References:
            [REF-JCGM-200-2012]. No mathematical equation is evaluated.

        """
        return tuple(self._observations)

    @property
    @_equation("EQ-MEAS-CAL-001")
    def fit(self) -> StraightLineFit | None:
        """Return the primary calibration line, or ``None``.

        References:
            [EQ-MEAS-CAL-001]. No other equation is evaluated.

        """
        if self._primary is None:
            return None
        return _fit_from_dict(self._fits[self._primary]["fit"])

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def result(self, kind: str) -> Any:
        """Return the latest stored result of a stage.

        Args:
            kind: ``"feasibility"``, ``"qc"``, ``"calibrate"`` (primary fit),
                ``"infer"`` (list), ``"bayes"`` (list), ``"design_search"``
                (list), ``"validate"``, ``"conformity"``,
                ``"decision"`` (list) or ``"proposal"`` (list).

        Returns:
            The stored mapping or list, ``None`` if the stage has not run.

        Raises:
            KeyError: If the kind is unknown.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        table: dict[str, Any] = {
            "feasibility": self._feasibility,
            "qc": self._qc,
            "calibrate": None if self._primary is None else self._fits[self._primary],
            "infer": list(self._inferences),
            "bayes": list(self._bayes),
            "design_search": list(self._searches),
            "validate": self._validation,
            "conformity": self._conformity,
            "decision": list(self._decisions),
            "proposal": list(self._proposals),
        }
        return table[kind]

    @_equation("EQ-MEAS-CAL-001")
    def fit_by_method(self, method: str) -> Mapping[str, Any] | None:
        """Return the stored calibration of one method, primary or not.

        Args:
            method: ``"ols"`` or ``"york"``.

        Returns:
            The stored mapping, or ``None``.

        References:
            [EQ-MEAS-CAL-001]. No other equation is evaluated.

        """
        return self._fits.get(method)

    # -------------------------------------------------------------- stages

    @_equation("EQ-MEAS-PLAN-002")
    @_source(
        "REF-JCGM-100-2008",
        where="Section 4.2.3, Eq. (5)",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (www.bipm.org).",
    )
    def assess_feasibility(
        self, *, sigma: float, shared_u: float, targets: Sequence[float]
    ) -> dict[str, Any]:
        """Check which target uncertainties of a mean are reachable.

        Args:
            sigma: Standard deviation of one reading's independent noise.
            shared_u: Standard uncertainty of the bias every reading shares.
            targets: Target standard uncertainties of the mean; the first is
                the objective, the others are reported for comparison.

        Returns:
            The stored result: per target the feasibility, the repeats ``n``
            and the achieved uncertainty. An infeasible target is a result,
            not a refusal.

        Raises:
            CampaignInputError: If an argument is outside its domain.

        References:
            [EQ-MEAS-PLAN-002], [REF-JCGM-100-2008, Section 4.2.3, Eq. (5)].

        """
        self._require("assess_feasibility", [_S.DRAFT])
        rows = []
        try:
            if not targets:
                raise ValueError("at least one target is required")
            for target in targets:
                plan = shared_bias_sample_size(sigma, shared_u, target)
                rows.append(
                    {
                        "target_u": plan.target_u,
                        "feasible": plan.feasible,
                        "n": plan.n,
                        "achieved_u": plan.achieved_u,
                    }
                )
        except (ValueError, TypeError) as error:
            self._block("assess_feasibility", str(error))
        payload = {
            "sigma": sigma,
            "shared_u": shared_u,
            "floor_u": abs(shared_u),
            "targets": rows,
            "summary": "; ".join(
                f"target {r['target_u']:g}: "
                + (f"n = {r['n']}" if r["feasible"] else "infeasible")
                for r in rows
            ),
        }
        self._commit("feasibility", payload, _S.FEASIBILITY_ASSESSED)
        return payload

    @_source("REF-MONTGOMERY-2017", where=None, relation="background")
    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def register_protocol(
        self, *, approved_by: str, description: str
    ) -> dict[str, Any]:
        """Register the protocol version 1 under a named approver.

        Args:
            approved_by: Name of the person who approved it (never inferred).
            description: What the protocol covers.

        Returns:
            The stored protocol record.

        Raises:
            CampaignInputError: If the approver or description is empty.

        References:
            [REF-MONTGOMERY-2017], [REF-UNCERTIS-REPORTING].

        """
        self._require("register_protocol", [_S.FEASIBILITY_ASSESSED])
        if not approved_by.strip() or not description.strip():
            self._block("register_protocol", "approved_by and description are required")
        payload = {
            "version": 1,
            "approved_by": approved_by,
            "description": description,
            "reason": "initial protocol",
            "models": self._config["models"],
            "constraints": self._config["constraints"],
            "summary": f"version 1 approved by {approved_by}",
        }
        self._commit("protocol", payload, _S.PROTOCOL_REGISTERED)
        return payload

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def amend_protocol(
        self, *, approved_by: str, reason: str, description: str = ""
    ) -> dict[str, Any]:
        """Register a new protocol version; earlier records stay as they are.

        Plans of earlier versions are superseded: their data stay in the
        record, but new data need a plan of the current version.

        Args:
            approved_by: Name of the approver.
            reason: Why the protocol changed.
            description: Optional new description (defaults to the last).

        Returns:
            The stored amendment.

        Raises:
            CampaignInputError: If the approver or reason is empty.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        self._require(
            "amend_protocol",
            [
                _S.PROTOCOL_REGISTERED,
                _S.PLAN_ISSUED,
                _S.DATA_INGESTED,
                _S.QC_REVIEWED,
                _S.NEXT_PLAN_PROPOSED,
                _S.FAILED,
                _S.INCOMPLETE,
            ],
        )
        if not approved_by.strip() or not reason.strip():
            self._block("amend_protocol", "approved_by and reason are required")
        version = self._current_version() + 1
        payload = {
            "version": version,
            "approved_by": approved_by,
            "description": description or self._protocols[-1]["description"],
            "reason": reason,
            "models": self._config["models"],
            "constraints": self._config["constraints"],
            "summary": f"version {version}: {reason}",
        }
        self._commit("amend", payload, _S.PROTOCOL_REGISTERED)
        return payload

    @_equation("EQ-STAT-007")
    @_source("REF-MONTGOMERY-2017", where=None, relation="background")
    def issue_plan(
        self,
        levels: Sequence[float],
        replicates: int,
        *,
        validation_levels: Sequence[float] = (),
        validation_replicates: int = 1,
        randomize: bool = True,
        cost_per_run: float = 0.0,
        label: str = "",
    ) -> dict[str, Any]:
        """Issue a run plan for the current protocol version.

        Calibration levels and validation (held-out) levels are planned and
        randomized together; every run carries its role. Issuing a plan does
        not mean it was performed; only ingested data do.

        Args:
            levels: Calibration reference levels.
            replicates: Replicates per calibration level.
            validation_levels: Held-out reference levels.
            validation_replicates: Replicates per held-out level.
            randomize: Randomize the run order (child seed of the plan) or
                use the standard order, which confounds levels with time.
            cost_per_run: Planned cost of one run.
            label: Free text.

        Returns:
            The stored plan: identifier, runs with roles, seed, order-level
            correlation, a confounding flag and the planned cost.

        Raises:
            CampaignBudgetError: If the plan exceeds the cost budget.
            CampaignInputError: If the levels, constraints or counts are
                invalid.

        References:
            [REF-MONTGOMERY-2017], [EQ-STAT-007].

        """
        self._require("issue_plan", [_S.PROTOCOL_REGISTERED, _S.NEXT_PLAN_PROPOSED])
        plan_id = f"P{len(self._plans) + 1}"
        seed_label = f"plan/{plan_id}"
        seed = self.child_seed(seed_label)
        try:
            if cost_per_run < 0.0 or not math.isfinite(cost_per_run):
                raise ValueError("cost_per_run must be finite and non-negative")
            all_levels = [*levels, *validation_levels]
            if len(set(all_levels)) != len(all_levels):
                raise ValueError("calibration and validation levels must be distinct")
            if validation_levels and not (
                isinstance(validation_replicates, int)
                and 1 <= validation_replicates <= replicates
            ):
                raise ValueError(
                    "validation_replicates must be between 1 and replicates"
                )
            if randomize:
                base = randomized_run_order(all_levels, replicates, seed)
            else:
                base = standard_run_order(all_levels, replicates)
        except (ValueError, TypeError) as error:
            self._block("issue_plan", str(error))
        validation_set = set(validation_levels)
        counts: dict[float, int] = {}
        runs: list[dict[str, Any]] = []
        for run in base.runs:
            if run.level in validation_set and run.replicate > validation_replicates:
                continue
            counts[run.level] = counts.get(run.level, 0) + 1
            runs.append(
                {
                    "run_id": f"{plan_id}-{run.run_id}",
                    "level": run.level,
                    "replicate": run.replicate,
                    "role": "validation"
                    if run.level in validation_set
                    else "calibration",
                }
            )
        for position, run_row in enumerate(runs):
            run_row["position"] = position
        constraints = self._config["constraints"]
        window = constraints.get("reference_range")
        if window is not None and any(
            not float(window[0]) <= v <= float(window[1]) for v in all_levels
        ):
            self._block(
                "issue_plan", f"a level lies outside the approved range {window}"
            )
        max_runs = constraints.get("max_runs")
        if max_runs is not None and len(runs) > int(max_runs):
            self._block(
                "issue_plan", f"{len(runs)} runs exceed the approved {max_runs}"
            )
        planned_cost = cost_per_run * len(runs)
        remaining = self.ledger().remaining_cost
        if remaining is not None and planned_cost > remaining + 1e-12:
            self._block(
                "issue_plan",
                f"planned cost {planned_cost:g} exceeds the remaining budget "
                f"{remaining:g}",
                budget=True,
            )
        positions = [float(r["position"]) for r in runs]
        values = [float(r["level"]) for r in runs]
        correlation = _pearson(positions, values) if len(set(values)) > 1 else None
        limit = float(QCPolicy().max_abs_order_correlation)
        payload = {
            "plan_id": plan_id,
            "protocol_version": self._current_version(),
            "label": label,
            "levels": list(map(float, levels)),
            "validation_levels": list(map(float, validation_levels)),
            "replicates": replicates,
            "randomized": randomize,
            "seed_label": seed_label,
            "seed": seed,
            "order_level_correlation": correlation,
            "confounded": correlation is not None and abs(correlation) > limit,
            "cost_per_run": cost_per_run,
            "planned_cost": planned_cost,
            "runs": runs,
            "summary": f"{plan_id}: {len(runs)} runs, "
            + ("randomized" if randomize else "standard order (not randomized)"),
        }
        self._commit("plan", payload, _S.PLAN_ISSUED)
        return payload

    @_source("REF-JCGM-200-2012", where=None, relation="background")
    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def ingest(
        self,
        raw_csv: str,
        *,
        plan_id: str,
        schema: Sequence[str],
        actual_cost: float | None = None,
        seed_label: str = "",
    ) -> dict[str, Any]:
        """Ingest raw records for a plan; they are never edited afterwards.

        The raw text is stored as received (flagged records such as a
        saturated indication stay in the record and are excluded only from
        analysis). Each run takes the role its plan gave it.

        Args:
            raw_csv: CSV text with the library's indication columns.
            plan_id: Plan the data belong to (current protocol version).
            schema: Columns the file must declare (``record_id``, ``run_id``,
                ``reference``, ``indication`` and ``unit`` are always
                required); extra columns such as ``instrument_id`` stay with
                the raw text.
            actual_cost: Cost incurred; defaults to the plan's cost per run
                times the new runs.
            seed_label: Name of the child stream that generated synthetic
                data, to track its seed in the ledger (empty for real data).

        Returns:
            The stored batch summary (without the raw text).

        Raises:
            CampaignInputError: If a declared column is missing, the file is
                malformed, a run was not planned or was already ingested, or
                the plan is unknown or superseded.

        References:
            [REF-JCGM-200-2012], [REF-UNCERTIS-REPORTING].

        """
        return self._ingest_text(
            raw_csv,
            plan_id=plan_id,
            schema=schema,
            actual_cost=actual_cost,
            seed_label=seed_label,
            dataset=None,
        )

    @_source("REF-JCGM-200-2012", where=None, relation="background")
    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def _ingest_text(
        self,
        raw_csv: str,
        *,
        plan_id: str,
        schema: Sequence[str],
        actual_cost: float | None,
        seed_label: str,
        dataset: Mapping[str, Any] | None,
        parse_text: str | None = None,
    ) -> dict[str, Any]:
        """Record one batch of raw text; shared by both ingestion routes.

        Args:
            raw_csv: The raw text as received, which is stored and hashed;
                CSV text with the library's indication columns unless
                ``parse_text`` is given.
            plan_id: Plan the data belong to.
            schema: Columns the file must declare.
            actual_cost: Cost incurred, or ``None`` for the plan's cost.
            seed_label: Name of the child stream of synthetic data.
            dataset: Dataset record of a manifest-checked batch, stored in
                the event under ``dataset``; ``None`` for raw text, which
                leaves the event exactly as before.
            parse_text: The same cells as comma text, for a manifest file
                that is tab-separated or JSON Lines; ``None`` parses
                ``raw_csv``.

        Returns:
            The stored batch summary (without the raw text).

        Raises:
            CampaignInputError: As for :meth:`ingest`.

        References:
            [REF-JCGM-200-2012], [REF-UNCERTIS-REPORTING].

        """
        self._require("ingest", [_S.PLAN_ISSUED, _S.DATA_INGESTED, _S.INCOMPLETE])
        plan = self._plans.get(plan_id)
        if plan is None:
            self._block("ingest", f"unknown plan {plan_id}")
        if plan["protocol_version"] != self._current_version():
            self._block(
                "ingest", f"plan {plan_id} belongs to a superseded protocol version"
            )
        text = raw_csv if parse_text is None else parse_text
        try:
            table = read_indications_csv(text, source=f"batch {len(self._batches) + 1}")
            reader = csv.DictReader(io.StringIO(text))
            header = reader.fieldnames or []
            missing = [c for c in schema if c not in header]
            if missing:
                raise ValueError(f"declared columns missing from the file: {missing}")
            rows = list(reader)
        except (ValueError, csv.Error) as error:
            self._block("ingest", str(error))
        planned = {r["run_id"]: r for r in plan["runs"]}
        warnings: list[str] = []
        for record in table.records:
            if record.run_id not in planned:
                self._block("ingest", f"run {record.run_id!r} is not in plan {plan_id}")
            if record.run_id in self._performed:
                self._block("ingest", f"run {record.run_id!r} was already ingested")
            level = planned[record.run_id]["level"]
            if abs(record.reference - level) > 1e-9 * max(1.0, abs(level)):
                warnings.append(
                    f"{record.record_id}: reference {record.reference:g} differs from "
                    f"the planned level {level:g}"
                )
        new_runs = sorted({r.run_id for r in table.records})
        cost = (
            plan["cost_per_run"] * len(new_runs) if actual_cost is None else actual_cost
        )
        if not math.isfinite(cost) or cost < 0.0:
            self._block("ingest", "actual_cost must be finite and non-negative")
        batch_id = f"B{len(self._batches) + 1}"
        units = {
            row["run_id"].strip(): (
                row.get("independent_unit") or row["run_id"]
            ).strip()
            for row in rows
        }
        missing_runs = [
            r for r in planned if r not in self._performed and r not in new_runs
        ]
        payload = {
            "batch_id": batch_id,
            "plan_id": plan_id,
            "schema": list(schema),
            "raw_csv": raw_csv,
            "content_sha256": sha256_text(raw_csv),
            "table_sha256": table.content_hash(),
            "run_ids": new_runs,
            "n_complete": len(table.complete()),
            "n_excluded": len(table.excluded()),
            "roles": {r: planned[r]["role"] for r in new_runs},
            "units": units,
            "cost": cost,
            "missing_run_ids": missing_runs,
            "warnings": warnings,
            **({} if dataset is None else {"dataset": dict(dataset)}),
            **(
                {"seed_label": seed_label, "seed": self.child_seed(seed_label)}
                if seed_label
                else {}
            ),
            "summary": f"{batch_id}: {len(table.records)} records for {plan_id}, "
            f"{len(missing_runs)} planned runs without data",
        }
        self._commit("ingest", payload, _S.DATA_INGESTED)
        return {k: v for k, v in payload.items() if k != "raw_csv"}

    @_equation("EQ-MEAS-OBS-005")
    @_source(
        "REF-NIST-FIPS-180-4",
        where="Section 6.2",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (nvlpubs.nist.gov).",
    )
    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def ingest_manifest(
        self,
        manifest: DatasetManifest,
        root: str | Path,
        *,
        plan_id: str,
        schema: Sequence[str],
        path: str | None = None,
        format: CsvFormat | JsonlFormat | None = None,  # noqa: A002
        limits: ResourceLimits | None = None,
        expected_digest: str | None = None,
        actual_cost: float | None = None,
        seed_label: str = "",
    ) -> dict[str, Any]:
        """Ingest one file of a dataset manifest after checking it.

        Experimental (unreleased; ADR-0372). The manifest is verified (size
        and SHA-256 of every raw file), the file is read once with its hash
        checked on the bytes and once more through
        :func:`~uncertis.measurement.read_dataset_csv`, so a file that
        changed after the verification is refused at read time. The declared
        columns must include the indication columns and ``schema``, and the
        declared units of ``indication`` and ``reference`` must equal the
        campaign's (when it names them). Every declared split is checked
        again: parts must be disjoint and every unit of the data must be in
        the declaration. The raw text then goes through the same route as
        :meth:`ingest`; the event also stores the manifest, its digest, the
        label, the file hash, the transformation steps, the row count per
        split part and the derived-cache key. A hash is an integrity check,
        not authenticity.

        Args:
            manifest: Dataset manifest with a registered label.
            root: Data directory the manifest paths are relative to.
            plan_id: Plan the data belong to (current protocol version).
            schema: Columns the file must declare (see :meth:`ingest`).
            path: File to ingest; omit when the manifest lists one file.
            format: Text format: comma- or tab-separated text with a decimal
                point and no units row (``CsvFormat``), or JSON Lines
                without a units line (``JsonlFormat``); the manifest must
                declare tab-separated text or JSON Lines in its ``parser``
                (ADR-0381). Defaults to the declared format with
                ``record_id`` as the row identifier.
            limits: Resource limits for reading the file.
            expected_digest: Manifest digest pinned from a trusted record
                (for example one registered before the data were
                collected); a different digest is refused.
            actual_cost: Cost incurred; defaults as in :meth:`ingest`.
            seed_label: Name of the child stream of simulated data.

        Returns:
            The stored batch summary (without the raw text), including the
            ``dataset`` record.

        Raises:
            CampaignInputError: If the label is missing or unknown, a real
                or reference dataset is offered to a synthetic campaign or with
                a seed label, the manifest digest is not the expected one, a
                file differs from the manifest or changed after
                verification, the columns, units or format do not fit, a
                split leaks units or does not cover the data, a missing-value
                token other than an empty cell is declared for ``reference``
                or ``indication``, an operating-system error occurs while
                the files are verified or read (the message holds the error
                type only, never a path), or any condition of :meth:`ingest`
                fails. The refusal is recorded as a ``blocked`` event.
            CampaignTransitionError: If the state does not allow ingestion.

        References:
            [REF-NIST-FIPS-180-4, Section 6.2], [REF-UNCERTIS-REPORTING],
            [EQ-MEAS-OBS-005].

        """
        self._require("ingest", [_S.PLAN_ISSUED, _S.DATA_INGESTED, _S.INCOMPLETE])
        try:
            prepared = prepare_manifest_batch(
                manifest,
                root,
                path=path,
                format=format,
                limits=limits,
                expected_digest=expected_digest,
                plan_id=plan_id,
                schema=schema,
                campaign_config_sha256=self.config_sha256,
                unit=str(self._config["unit"]),
                reference_unit=str(self._config["reference_unit"]),
                synthetic=bool(self._config["synthetic"]),
                seed_label=seed_label,
            )
        except ManifestIngestError as error:
            self._block("ingest", f"manifest refused, {error}")
        return self._ingest_text(
            prepared.raw_csv,
            plan_id=plan_id,
            schema=schema,
            actual_cost=actual_cost,
            seed_label=seed_label,
            dataset=prepared.dataset,
            parse_text=(
                None
                if prepared.indication_text == prepared.raw_csv
                else prepared.indication_text
            ),
        )

    @_equation("EQ-MEAS-TRC-001")
    @_source("REF-ISO-IEC-17025-2017", where=None, relation="background")
    def review_quality(
        self,
        policy: QCPolicy,
        *,
        traceability: TraceabilityGraph | None = None,
        instrument_id: str | None = None,
        when: date | None = None,
    ) -> dict[str, Any]:
        """Review the ingested data against a predeclared policy.

        Findings (excluded records, a low usable fraction, a plan confounded
        with time, an inapplicable certificate) are recorded as flags. They
        do not stop the campaign, except that the policy
        ``certificate_policy="block"`` refuses a review whose certificate
        check fails.

        Args:
            policy: The quality policy.
            traceability: Optional calibration chain with its certificates.
            instrument_id: Instrument to check in the chain.
            when: Measurement date for the certificate check.

        Returns:
            The stored review.

        Raises:
            CampaignInputError: If the policy or the chain request is
                invalid, or a blocking certificate policy is violated.

        References:
            [EQ-MEAS-TRC-001], [REF-ISO-IEC-17025-2017].

        """
        self._require("review_quality", [_S.DATA_INGESTED])
        if not (
            0.0 <= policy.min_complete_fraction <= 1.0
            and 0.0 < policy.max_abs_order_correlation <= 1.0
            and policy.certificate_policy in ("flag", "block")
        ):
            self._block("review_quality", "the quality policy is out of range")
        certificate: dict[str, Any] | None = None
        if traceability is not None:
            if instrument_id is None or when is None:
                self._block("review_quality", "instrument_id and when are required")
            try:
                found = traceability.assess(instrument_id, when)
            except (KeyError, ValueError) as error:
                self._block("review_quality", str(error))
            certificate = {
                "instrument_id": instrument_id,
                "when": when.isoformat(),
                "state": found.state.value,
                "path": list(found.path),
                "certificates": list(found.certificates),
                "problems": list(found.problems),
                "notes": list(found.notes),
            }
            if policy.certificate_policy == "block" and found.problems:
                self._block("review_quality", "; ".join(found.problems))
        records = [o.record for o in self._observations]
        excluded = [
            {
                "record_id": r.record_id,
                "run_id": r.run_id,
                "status": r.status,
                "reason": "missing indication" if r.indication is None else r.status,
            }
            for r in records
            if not r.is_complete
        ]
        statuses: dict[str, int] = {}
        for r in records:
            statuses[r.status] = statuses.get(r.status, 0) + 1
        fraction = (len(records) - len(excluded)) / len(records) if records else 0.0
        flags = []
        if fraction < policy.min_complete_fraction:
            flags.append(
                f"usable fraction {fraction:.3f} is below "
                f"{policy.min_complete_fraction:g}"
            )
        flags += [f"excluded {e['record_id']}: {e['reason']}" for e in excluded]
        correlations = {}
        current = self._current_version()
        for plan_id, plan in self._plans.items():
            r = plan["order_level_correlation"]
            if plan["protocol_version"] == current and r is not None:
                correlations[plan_id] = r
                if abs(r) > policy.max_abs_order_correlation:
                    flags.append(
                        f"{plan_id}: run order correlates with level (r = {r:.3f}); "
                        "levels are confounded with time"
                    )
        if certificate is not None and certificate["problems"]:
            flags.append(
                f"certificate check for {instrument_id}: {certificate['state']}: "
                + "; ".join(certificate["problems"])
            )
        payload = {
            "policy": {
                "min_complete_fraction": policy.min_complete_fraction,
                "max_abs_order_correlation": policy.max_abs_order_correlation,
                "certificate_policy": policy.certificate_policy,
            },
            "n_records": len(records),
            "n_complete": len(records) - len(excluded),
            "complete_fraction": fraction,
            "status_counts": statuses,
            "excluded": excluded,
            "order_correlation": correlations,
            "certificate": certificate,
            "flags": flags,
            "passed": not flags,
            "summary": f"{len(flags)} flags",
        }
        self._commit("qc", payload, _S.QC_REVIEWED)
        return payload

    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def _usable(
        self, role: str, run_ids: Sequence[str] | None = None
    ) -> list[Observation]:
        """Return the complete observations of one role.

        Args:
            role: ``"calibration"`` or ``"validation"``.
            run_ids: Optional restriction to these runs.

        Returns:
            The usable observations, in ingestion order.

        References:
            [REF-JCGM-100-2008]. No mathematical equation is evaluated.

        """
        wanted = None if run_ids is None else set(run_ids)
        return [
            o
            for o in self._observations
            if o.record.is_complete
            and self._roles.get(o.record.run_id) == role
            and (wanted is None or o.record.run_id in wanted)
        ]

    @_equation("EQ-MEAS-CAL-001")
    @_equation("EQ-MEAS-CAL-003")
    @_source(
        "REF-JCGM-100-2008",
        where="Section H.3",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (www.bipm.org).",
    )
    @_source(
        "REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004", where=None, relation="background"
    )
    def calibrate(
        self,
        *,
        method: str = "ols",
        u_reference: float = 0.0,
        u_indication: float = 1.0,
        run_ids: Sequence[str] | None = None,
        primary: bool = True,
        max_iterations: int = 200,
    ) -> dict[str, Any]:
        """Fit the calibration line to the calibration-role records.

        Records held out for validation are never used. Asking for them by
        ``run_ids`` is refused until they are reclassified. A fit that does
        not converge is stored with ``outcome="unsuccessful"``; later stages
        still run and carry the warning.

        Args:
            method: ``"ols"`` (exact references) or ``"york"``
                (errors-in-variables with stated uncertainties).
            u_reference: York only: standard uncertainty of each reference.
            u_indication: York only: standard uncertainty of each indication.
            run_ids: Restrict the fit to these runs.
            primary: Whether later stages use this fit.
            max_iterations: York iteration limit.

        Returns:
            The stored calibration, with residuals and the calibrated range.

        Raises:
            CampaignInputError: If the method is unknown, a requested run is
                not a calibration run, or the usable data cannot determine a
                line (fewer than three records or two levels).

        References:
            [EQ-MEAS-CAL-001], [EQ-MEAS-CAL-003], [REF-JCGM-100-2008],
            [REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004].

        """
        self._require("calibrate", [_S.QC_REVIEWED, _S.INFERENCE_COMPLETE])
        if method not in ("ols", "york"):
            self._block("calibrate", f"unknown method {method!r}")
        if run_ids is not None:
            wrong = [r for r in run_ids if self._roles.get(r) != "calibration"]
            if wrong:
                held = [r for r in wrong if self._roles.get(r) == "validation"]
                hint = (
                    f"; {held} are held out for validation, reclassify them first"
                    if held
                    else ""
                )
                self._block("calibrate", f"runs {wrong} are not calibration runs{hint}")
        data = self._usable("calibration", run_ids)
        xs = [o.record.reference for o in data]
        zs = [
            float(o.record.indication) for o in data if o.record.indication is not None
        ]
        if len(data) < 3 or len(set(xs)) < 2:
            self._block(
                "calibrate",
                f"{len(data)} usable records at {len(set(xs))} levels cannot "
                "determine a calibration line",
            )
        try:
            if method == "ols":
                fit = ols_line(xs, zs)
            else:
                fit = york_line(
                    xs,
                    zs,
                    [u_reference] * len(xs),
                    [u_indication] * len(xs),
                    max_iterations=max_iterations,
                )
        except (ValueError, ArithmeticError) as error:
            self._block("calibrate", f"{method} fit failed on its inputs: {error}")
        residuals = [
            {
                "record_id": o.record.record_id,
                "run_id": o.record.run_id,
                "reference": o.record.reference,
                "indication": z,
                "fitted": fit.predict(o.record.reference),
                "residual": z - fit.predict(o.record.reference),
                "session": o.extras.get("session", ""),
                "instrument_id": o.extras.get("instrument_id", ""),
            }
            for o, z in zip(data, zs, strict=True)
        ]
        warnings = [] if fit.converged else [f"{method} fit did not converge"]
        payload = {
            "method": method,
            "primary": primary,
            "fit": _fit_to_dict(fit),
            "u_reference": u_reference,
            "u_indication": u_indication,
            "n": len(data),
            "levels": sorted(set(xs)),
            "calibrated_range": [min(xs), max(xs)],
            "outcome": "ok" if fit.converged else "unsuccessful",
            "residuals": residuals,
            "reclassified_runs_used": sorted(
                r for r in {o.record.run_id for o in data} if r in self._reclassified
            ),
            "warnings": warnings,
            "summary": f"{method}: slope {fit.slope:.6g}, "
            f"intercept {fit.intercept:.6g}",
        }
        self._commit("calibrate", payload, _S.INFERENCE_COMPLETE)
        return payload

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
    @_source("REF-JCGM-101-2008", where=None, relation="background")
    def infer(
        self,
        *,
        indication: float,
        u_indication: float,
        u_reference_offset: float = 0.0,
        monte_carlo_draws: int = 0,
        label: str = "",
    ) -> dict[str, Any]:
        """Infer a reference value from a new indication with the primary fit.

        The first-order uncertainty uses the fit covariance; where the
        coefficients at zero cancel, because the references lie far from
        zero, it is formed about the centre that the fit carries. The shared
        reference offset, which repeats cannot reduce, is added in quadrature.
        A result outside the calibrated range carries an extrapolation
        warning; it is not refused.

        Args:
            indication: New indication.
            u_indication: Its standard uncertainty.
            u_reference_offset: Standard uncertainty of the common reference
                offset.
            monte_carlo_draws: Draws of the Monte Carlo check (0 or at least
                1000).
            label: Name of the inferred item.

        Returns:
            The stored inference.

        Raises:
            CampaignInputError: If there is no primary fit with a covariance
                or an argument is invalid.

        References:
            [EQ-MEAS-CAL-004], [REF-JCGM-100-2008, Section H.3.4],
            [REF-JCGM-101-2008].

        """
        self._require("infer", [_S.INFERENCE_COMPLETE, _S.VALIDATION_EVALUATED])
        fit = self.fit
        if fit is None or fit.covariance is None or self._primary is None:
            self._block("infer", "a primary fit with a covariance is required")
        index = len(self._inferences) + 1
        seed_label = f"infer/{index}"
        seed = self.child_seed(seed_label)
        try:
            found = fit.inverse_prediction(
                indication,
                u_indication,
                monte_carlo_draws=monte_carlo_draws,
                seed=seed if monte_carlo_draws else None,
            )
            if u_reference_offset < 0.0 or not math.isfinite(u_reference_offset):
                raise ValueError("u_reference_offset must be finite and non-negative")
        except (ValueError, TypeError) as error:
            self._block("infer", str(error))
        low, high = self._fits[self._primary]["calibrated_range"]
        extrapolating = not low <= found.x <= high
        warnings = list(self._fits[self._primary]["warnings"])
        if extrapolating:
            warnings.append(
                f"extrapolation: {found.x:.4g} lies outside the calibrated range "
                f"[{low:g}, {high:g}]"
            )
        if found.relative_gap is not None and abs(found.relative_gap) > 0.01:
            warnings.append(
                f"first-order uncertainty is {found.relative_gap:+.1%} off the "
                "Monte Carlo value"
            )
        payload = {
            "label": label or f"item-{index}",
            "index": index,
            "fit_method": self._primary,
            "indication": indication,
            "u_indication": u_indication,
            "u_reference_offset": u_reference_offset,
            "x": found.x,
            "u_first_order": found.u_first_order,
            "u_combined": math.hypot(found.u_first_order, u_reference_offset),
            "gradient": list(found.gradient),
            "u_monte_carlo": found.u_monte_carlo,
            "mc_standard_error": found.monte_carlo_standard_error,
            "relative_gap": found.relative_gap,
            "draws": found.draws,
            "seed_label": seed_label,
            "seed": seed,
            "calibrated_range": [low, high],
            "extrapolation": extrapolating,
            "warnings": warnings,
            "summary": f"x = {found.x:.6g}",
        }
        self._commit("infer", payload, self._state)
        return payload

    @_equation("EQ-BAYES-NIG-001")
    @_equation("EQ-WF-CAMPAIGN-001")
    @_source(
        "REF-GELMAN-ETAL-2013",
        where="Section 14.2",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (sites.stat.columbia.edu).",
    )
    @_source("REF-MURPHY-2012", where="Section 7.6.3", relation="background")
    def infer_bayesian(
        self,
        *,
        prior_mean: Sequence[float],
        prior_scale: Sequence[Sequence[float]],
        prior_shape: float,
        prior_rate: float,
        run_ids: Sequence[str] | None = None,
        interval_probability: float = 0.95,
        label: str = "",
    ) -> dict[str, Any]:
        """Infer the calibration line with a normal-inverse-gamma posterior.

        The model is ``z = b + a x + e`` with ``e ~ N(0, sigma^2)`` for the
        calibration-role records (the data of :meth:`calibrate`), with the
        prior ``sigma^2 ~ InvGamma(shape, rate)`` and ``(b, a) | sigma^2 ~
        N(prior_mean, sigma^2 prior_scale)``. The prior is an explicit
        argument and is stored in the event with the numbers it produced;
        nothing is defaulted. The stored posterior has the coefficient mean,
        the covariance ``rate_n / (shape_n - 1) V_n`` of the Student-t
        marginal, credible intervals, and the comparison with the ordinary
        least-squares line fitted to the same records: as ``prior_scale``
        grows and ``shape`` and ``rate`` shrink, the posterior mean tends to
        the least-squares coefficients and the covariance to the
        residual-scale covariance [EQ-WF-CAMPAIGN-001]. Held-out validation
        runs are never used. A prior that disagrees with the data is a result
        (see ``prior_weight``), not a refusal.

        Args:
            prior_mean: Prior mean ``(intercept, slope)``.
            prior_scale: Symmetric positive-definite 2 by 2 matrix ``V_0``,
                in units of ``sigma^2``.
            prior_shape: Positive inverse-gamma shape of ``sigma^2``.
            prior_rate: Positive inverse-gamma rate of ``sigma^2``.
            run_ids: Restrict the data to these calibration runs.
            interval_probability: Central probability of the credible
                intervals, in ``(0, 1)``.
            label: Name of the posterior.

        Returns:
            The stored posterior, with the prior under ``inputs``.

        Raises:
            CampaignInputError: If there is no calibration yet, the prior is
                invalid, a requested run is not a calibration run, or the
                data cannot determine a line.

        References:
            [EQ-WF-CAMPAIGN-001], [EQ-BAYES-NIG-001], [REF-GELMAN-ETAL-2013],
            [REF-MURPHY-2012].

        """
        self._require(
            "infer_bayesian", [_S.INFERENCE_COMPLETE, _S.VALIDATION_EVALUATED]
        )
        if self._primary is None:
            self._block("infer_bayesian", "a calibration fit is required first")
        index = len(self._bayes) + 1
        inputs = {
            "prior_mean": [float(v) for v in prior_mean],
            "prior_scale": [[float(v) for v in row] for row in prior_scale],
            "prior_shape": float(prior_shape),
            "prior_rate": float(prior_rate),
            "run_ids": None if run_ids is None else sorted(run_ids),
            "interval_probability": float(interval_probability),
        }
        try:
            body = self._bayes_posterior(inputs)
        except (ValueError, TypeError, ArithmeticError) as error:
            self._block("infer_bayesian", str(error))
        payload = {
            "label": label or f"posterior-{index}",
            "index": index,
            "inputs": inputs,
            **body,
            "summary": f"posterior intercept {body['intercept']:.6g}, "
            f"slope {body['slope']:.6g}",
        }
        self._commit("bayes", payload)
        return payload

    @_equation("EQ-BAYES-NIG-001")
    @_equation("EQ-MEAS-CAL-001")
    @_equation("EQ-WF-CAMPAIGN-001")
    def _bayes_posterior(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        """Compute the posterior of the calibration line from stored inputs.

        This is the one function that both the live stage and the replay
        check call, so a resumed record is recomputed by the code that wrote
        it.

        Args:
            inputs: The ``inputs`` mapping of a ``bayes`` event.

        Returns:
            The derived part of the payload (everything but the label, the
            index, the inputs and the summary).

        Raises:
            ValueError: If the prior, the runs or the data are invalid.

        References:
            [EQ-WF-CAMPAIGN-001], [EQ-BAYES-NIG-001], [EQ-MEAS-CAL-001].

        """
        mean = [float(v) for v in inputs["prior_mean"]]
        scale = [[float(v) for v in row] for row in inputs["prior_scale"]]
        if len(mean) != 2 or len(scale) != 2 or any(len(r) != 2 for r in scale):
            raise ValueError(
                "the prior is for (intercept, slope): a mean of length 2 and "
                "a 2 by 2 scale matrix"
            )
        probability = float(inputs["interval_probability"])
        ids = inputs["run_ids"]
        if ids is not None:
            wrong = [r for r in ids if self._roles.get(r) != "calibration"]
            if wrong:
                raise ValueError(f"runs {wrong} are not calibration runs")
        data = self._usable("calibration", ids)
        xs = [o.record.reference for o in data]
        zs = [
            float(o.record.indication) for o in data if o.record.indication is not None
        ]
        if len(data) < 3 or len(set(xs)) < 2:
            raise ValueError(
                f"{len(data)} usable records at {len(set(xs))} levels cannot "
                "determine a calibration line"
            )
        prior = NormalInverseGamma(
            tuple(mean),
            tuple(tuple(r) for r in scale),
            float(inputs["prior_shape"]),
            float(inputs["prior_rate"]),
        )
        design = [(1.0, x) for x in xs]
        post = condition_linear_normal_inverse_gamma(prior, design, zs)
        factor = post.rate / (post.shape - 1.0)
        covariance = [[factor * v for v in row] for row in post.scale_matrix]
        marginal = post.coefficient_marginal()
        low_b, high_b = post.coefficient_interval(0, probability)
        low_a, high_a = post.coefficient_interval(1, probability)
        low_v, high_v = post.noise_variance_interval(probability)
        ols = ols_line(xs, zs)
        assert ols.covariance is not None
        (va, cab), (_, vb) = ols.covariance
        ols_cov = [[vb, cab], [cab, va]]
        precision = inverse_spd(prior.scale_matrix)
        gram_trace = len(xs) + math.fsum(x * x for x in xs)
        return {
            "n": len(data),
            "run_ids_used": sorted({o.record.run_id for o in data}),
            "levels_used": xs,
            "intercept": post.mean[0],
            "slope": post.mean[1],
            "posterior": {
                "mean": list(post.mean),
                "scale_matrix": [list(r) for r in post.scale_matrix],
                "shape": post.shape,
                "rate": post.rate,
            },
            "covariance": covariance,
            "marginal_scale": [list(r) for r in marginal.scale_matrix],
            "degrees_of_freedom": post.degrees_of_freedom,
            "noise_variance_mean": post.noise_variance_mean,
            "interval_probability": probability,
            "intercept_interval": [low_b, high_b],
            "slope_interval": [low_a, high_a],
            "noise_variance_interval": [low_v, high_v],
            "prior_weight": (precision[0][0] + precision[1][1]) / gram_trace,
            "frequentist": {
                "method": "ols",
                "intercept": ols.intercept,
                "slope": ols.slope,
                "covariance": ols_cov,
                "intercept_difference": post.mean[0] - ols.intercept,
                "slope_difference": post.mean[1] - ols.slope,
                "covariance_ratio": [
                    [covariance[i][j] / ols_cov[i][j] for j in range(2)]
                    for i in range(2)
                ],
            },
        }

    @_equation("EQ-MEAS-DES-014")
    @_equation("EQ-OED-EIG-LIN-001")
    @_equation("EQ-WF-CAMPAIGN-002")
    @_source("REF-CHALONER-VERDINELLI-1995", where=None, relation="background")
    def search_design(
        self,
        *,
        candidates: Sequence[float],
        criterion: str = "d_optimal",
        goal: Sequence[float] | None = None,
        noise_variance: float | None = None,
        cost_per_run: float = 0.0,
        posterior: int | None = None,
        label: str = "",
    ) -> dict[str, Any]:
        """Rank candidate next calibration levels and choose one.

        For every candidate level ``x`` the stage scores one additional run
        at ``x`` on top of the runs behind the chosen Bayesian posterior:
        ``"d_optimal"`` by the information gain ``1/2 log(1 + (1, x) V_n
        (1, x)')`` in nats (larger is better) and ``"goal_variance"`` by the
        posterior variance of the goal ``c' (intercept, slope)`` after the
        run (smaller is better) [EQ-WF-CAMPAIGN-002]. Both use one plug-in
        noise variance, recorded in the event: the posterior mean of
        ``sigma^2`` unless given. Candidates are ordered by score (ties by
        cost, then level); the chosen level is the best affordable one. When
        no candidate is affordable the recommendation is to stop; that, like a
        small gain, is a result and does not block the stage.

        Args:
            candidates: Finite, distinct candidate reference levels.
            criterion: ``"d_optimal"`` or ``"goal_variance"``.
            goal: Contrast ``c`` over ``(intercept, slope)`` (for the
                prediction at ``x0`` use ``(1, x0)``); required by
                ``"goal_variance"`` and, when given, reported for both.
            noise_variance: Plug-in ``sigma^2``, or ``None`` for the
                posterior mean.
            cost_per_run: Cost of one run, finite and non-negative.
            posterior: Index (from 1) of a stored Bayesian posterior (the
                last by default).
            label: Free text.

        Returns:
            The stored ranking and the chosen level (``None`` to stop).

        Raises:
            CampaignInputError: If there is no posterior, a candidate is not
                finite, repeated or outside the approved reference range, or
                an argument is invalid.

        References:
            [EQ-WF-CAMPAIGN-002], [EQ-OED-EIG-LIN-001], [EQ-MEAS-DES-014],
            [REF-CHALONER-VERDINELLI-1995].

        """
        self._require(
            "search_design",
            [_S.INFERENCE_COMPLETE, _S.VALIDATION_EVALUATED, _S.DECISION_RECORDED],
        )
        if not self._bayes:
            self._block("search_design", "a Bayesian posterior is required first")
        index = len(self._searches) + 1
        inputs = {
            "posterior_index": len(self._bayes) if posterior is None else posterior,
            "criterion": criterion,
            "candidates": [float(v) for v in candidates],
            "goal": None if goal is None else [float(v) for v in goal],
            "noise_variance": None if noise_variance is None else float(noise_variance),
            "cost_per_run": float(cost_per_run),
        }
        try:
            body = self._search_ranking(inputs)
        except (ValueError, TypeError, IndexError, ArithmeticError) as error:
            self._block("search_design", str(error))
        payload = {
            "label": label or f"search-{index}",
            "index": index,
            "inputs": inputs,
            **body,
            "summary": "recommendation: "
            + ("stop" if body["chosen"] is None else f"level {body['chosen']:g}"),
        }
        self._commit("design_search", payload)
        return payload

    @_equation("EQ-MEAS-DES-014")
    @_equation("EQ-OED-EIG-LIN-001")
    @_equation("EQ-WF-CAMPAIGN-002")
    def _search_ranking(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        """Score and rank the candidate levels of a design search.

        Args:
            inputs: The ``inputs`` mapping of a ``design_search`` event.

        Returns:
            The derived part of the payload.

        Raises:
            ValueError: If an input is invalid.
            IndexError: If the posterior index does not exist.

        References:
            [EQ-WF-CAMPAIGN-002], [EQ-OED-EIG-LIN-001], [EQ-MEAS-DES-014].

        """
        criterion = inputs["criterion"]
        if criterion not in ("d_optimal", "goal_variance"):
            raise ValueError(f"unknown criterion {criterion!r}")
        position = int(inputs["posterior_index"])
        if not 1 <= position <= len(self._bayes):
            raise IndexError(f"no posterior number {position}")
        stored = self._bayes[position - 1]
        levels = [float(v) for v in inputs["candidates"]]
        if not levels or len(set(levels)) != len(levels):
            raise ValueError("candidates must be a non-empty set of distinct levels")
        if any(not math.isfinite(v) for v in levels):
            raise ValueError("candidates must be finite")
        window = self._config["constraints"].get("reference_range")
        if window is not None and any(
            not float(window[0]) <= v <= float(window[1]) for v in levels
        ):
            raise ValueError(f"a candidate lies outside the approved range {window}")
        cost = float(inputs["cost_per_run"])
        if cost < 0.0 or not math.isfinite(cost):
            raise ValueError("cost_per_run must be finite and non-negative")
        goal = inputs["goal"]
        if goal is not None:
            goal = [float(v) for v in goal]
            if len(goal) != 2 or not all(math.isfinite(v) for v in goal):
                raise ValueError("goal is a finite contrast of length 2")
            if not any(goal):
                raise ValueError("goal must not be zero")
        if criterion == "goal_variance" and goal is None:
            raise ValueError("the goal_variance criterion needs a goal")
        given = inputs["noise_variance"]
        if given is not None and not (math.isfinite(given) and given > 0.0):
            raise ValueError("noise_variance must be positive and finite")
        s2 = float(stored["noise_variance_mean"] if given is None else given)
        v_n = stored["posterior"]["scale_matrix"]
        v_0 = stored["inputs"]["prior_scale"]
        existing = [float(x) for x in stored["levels_used"]]

        def basis(point: Sequence[float]) -> tuple[float, float]:
            """Return the straight-line basis ``(1, x)`` of a design point.

            References:
                [EQ-WF-CAMPAIGN-002]. No other equation is evaluated.

            """
            return (1.0, float(point[0]))

        def variance(point: Sequence[float]) -> float:
            """Return the constant plug-in noise variance.

            References:
                [EQ-WF-CAMPAIGN-002]. No equation is evaluated.

            """
            return s2

        problem = MeasurementAwareDesignProblem(
            tuple((v,) for v in levels), basis, variance
        )
        prior_cov = tuple(tuple(s2 * v for v in row) for row in v_0)
        posterior_cov = tuple(tuple(s2 * v for v in row) for row in v_n)

        def goal_after(extra: Sequence[float]) -> float:
            """Return the posterior variance of the goal after extra runs.

            References:
                [EQ-WF-CAMPAIGN-002], [EQ-MEAS-DES-014].

            """
            assert goal is not None
            return goal_oriented_variance(
                problem, [*existing, *extra], goal, prior_covariance=prior_cov
            )

        remaining = self.ledger().remaining_cost
        affordable = remaining is None or cost <= remaining + 1e-12
        baseline = None if goal is None else goal_after(())
        rows: list[dict[str, Any]] = []
        for level in levels:
            gain = linear_gaussian_information_gain(
                ((1.0, level),), posterior_cov, noise_variances=(s2,)
            )
            after = None if goal is None else goal_after((level,))
            rows.append(
                {
                    "level": level,
                    "information_gain": gain,
                    "goal_variance": after,
                    "goal_variance_reduction": (
                        None if after is None or baseline is None else baseline - after
                    ),
                    "cost": cost,
                    "affordable": affordable,
                }
            )
        if criterion == "d_optimal":
            rows.sort(key=lambda r: (-r["information_gain"], r["cost"], r["level"]))
        else:
            rows.sort(key=lambda r: (r["goal_variance"], r["cost"], r["level"]))
        for rank, row in enumerate(rows, start=1):
            row["rank"] = rank
        usable = [r for r in rows if r["affordable"]]
        chosen = usable[0]["level"] if usable else None
        return {
            "noise_variance_used": s2,
            "noise_variance_source": (
                "posterior mean of sigma^2" if given is None else "given"
            ),
            "baseline_goal_variance": baseline,
            "ranking": rows,
            "chosen": chosen,
            "remaining_cost": remaining,
            "reason": (
                f"best of {len(rows)} candidates by {criterion}"
                if usable
                else "no candidate is affordable within the remaining budget"
            ),
        }

    @_equation("EQ-MEAS-CAL-004")
    @_equation("EQ-MEAS-HOLD-001")
    @_source("REF-JCGM-100-2008", where="Section 5.1.2", relation="background")
    def validate(
        self,
        *,
        limit: float,
        u_indication: float,
        u_reference: float = 0.0,
    ) -> dict[str, Any]:
        """Check the primary fit on the held-out validation runs.

        Each held-out level is inverted from its mean indication and compared
        with its reference through the normalized error. A level outside the
        calibrated range carries an extrapolation warning. A failed check is
        a result.

        Args:
            limit: Limit on the absolute normalized error.
            u_indication: Standard uncertainty of one indication.
            u_reference: Standard uncertainty of the held-out references.

        Returns:
            The stored validation.

        Raises:
            CampaignInputError: If there is no primary fit with a covariance
                or no independent validation run (a run that was
                reclassified is no longer independent).

        References:
            [EQ-MEAS-HOLD-001], [EQ-MEAS-CAL-004], [REF-JCGM-100-2008].

        """
        self._require("validate", [_S.INFERENCE_COMPLETE])
        fit = self.fit
        if fit is None or fit.covariance is None or self._primary is None:
            self._block("validate", "a primary fit with a covariance is required")
        data = [
            o
            for o in self._usable("validation")
            if o.record.run_id not in self._reclassified
        ]
        if not data:
            note = (
                f"; {self._pending_validation} new validation request(s) open"
                if self._pending_validation
                else ""
            )
            self._block("validate", "no independent validation run is available" + note)
        low, high = self._fits[self._primary]["calibrated_range"]
        by_level: dict[float, list[float]] = {}
        for o in data:
            if o.record.indication is not None:
                by_level.setdefault(o.record.reference, []).append(o.record.indication)
        checks = []
        try:
            for level in sorted(by_level):
                result = holdout_check(
                    fit,
                    by_level[level],
                    level,
                    u_indication=u_indication,
                    limit=limit,
                    u_reference=u_reference,
                )
                outside = not low <= level <= high
                checks.append(
                    {
                        "reference": level,
                        "n": len(by_level[level]),
                        "mean_indication": result.indication,
                        "predicted": result.prediction.x,
                        "u_predicted": result.prediction.u_first_order,
                        "normalized_error": result.normalized_error,
                        "limit": limit,
                        "passed": result.passed,
                        "extrapolation": outside,
                        "warning": (
                            f"extrapolation: {level:g} is outside the calibrated "
                            f"range [{low:g}, {high:g}]"
                            if outside
                            else ""
                        ),
                    }
                )
        except ValueError as error:
            self._block("validate", str(error))
        coverage = sum(1 for c in checks if c["passed"]) / len(checks)
        payload = {
            "fit_method": self._primary,
            "calibrated_range": [low, high],
            "checks": checks,
            "coverage": coverage,
            "run_ids": sorted({o.record.run_id for o in data}),
            "warnings": [c["warning"] for c in checks if c["warning"]],
            "summary": f"{sum(1 for c in checks if c['passed'])} of {len(checks)} "
            "held-out levels within the limit",
        }
        self._commit("validate", payload, _S.VALIDATION_EVALUATED)
        return payload

    @_equation("EQ-MEAS-CONF-001")
    @_source(
        "REF-JCGM-106-2012",
        where="Section 8.3",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (www.bipm.org).",
    )
    def assess_conformity(
        self,
        *,
        lower: float | None = None,
        upper: float | None = None,
        accept_threshold: float,
        reject_threshold: float,
        inference: int | None = None,
        mean: float | None = None,
        standard_deviation: float | None = None,
    ) -> dict[str, Any]:
        """Apply a decision rule with an inconclusive region to an inference.

        The state of knowledge is the combined uncertainty of a stored
        inference (the last one by default) or an explicit mean and standard
        deviation. The decision, its probability and its specific risk are
        recorded together with the evidence status of the quality review.

        Args:
            lower: Lower tolerance limit or ``None``.
            upper: Upper tolerance limit or ``None``.
            accept_threshold: Smallest conformance probability that accepts.
            reject_threshold: Largest conformance probability that rejects.
            inference: Index (from 1) of a stored inference.
            mean: Explicit mean, instead of an inference.
            standard_deviation: Explicit standard deviation.

        Returns:
            The stored decision.

        Raises:
            CampaignInputError: If no inference exists, the rule is invalid
                or the limits are.

        References:
            [EQ-MEAS-CONF-001], [REF-JCGM-106-2012, Section 8.3].

        """
        self._require("assess_conformity", [_S.VALIDATION_EVALUATED])
        if mean is not None and standard_deviation is not None:
            source = "explicit"
            m, s = mean, standard_deviation
        else:
            if not self._inferences:
                self._block("assess_conformity", "no inference to decide on")
            index = len(self._inferences) if inference is None else inference
            if not 1 <= index <= len(self._inferences):
                self._block("assess_conformity", f"no inference number {index}")
            chosen = self._inferences[index - 1]
            source = f"inference {index} ({chosen['label']})"
            m, s = chosen["x"], chosen["u_combined"]
        try:
            result = decide_conformity(
                m,
                s,
                lower=lower,
                upper=upper,
                accept_threshold=accept_threshold,
                reject_threshold=reject_threshold,
            )
        except ValueError as error:
            self._block("assess_conformity", str(error))
        payload = {
            "source": source,
            "mean": m,
            "standard_deviation": s,
            "lower": lower,
            "upper": upper,
            "decision": str(result.decision),
            "conformance_probability": result.conformance_probability,
            "specific_risk": result.specific_risk,
            "accept_threshold": result.accept_threshold,
            "reject_threshold": result.reject_threshold,
            "interpretation": result.interpretation,
            "evidence_status": (
                "not assessed"
                if self._qc is None or self._qc["certificate"] is None
                else self._qc["certificate"]["state"]
            ),
            "summary": f"{result.decision}, p_c = {result.conformance_probability:.4g}",
        }
        self._commit("conformity", payload, _S.VALIDATION_EVALUATED)
        return payload

    @_source("REF-JCGM-106-2012", where=None, relation="background")
    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def record_decision(self, *, decided_by: str, text: str) -> dict[str, Any]:
        """Record the decision a named person took on the evidence.

        Args:
            decided_by: Name of the person (never inferred).
            text: The decision.

        Returns:
            The stored decision with a snapshot of the supporting results.

        Raises:
            CampaignInputError: If the name or text is empty.

        References:
            [REF-JCGM-106-2012], [REF-UNCERTIS-REPORTING].

        """
        self._require("record_decision", [_S.VALIDATION_EVALUATED])
        if not decided_by.strip() or not text.strip():
            self._block("record_decision", "decided_by and text are required")
        payload = {
            "decided_by": decided_by,
            "text": text,
            "conformity": None
            if self._conformity is None
            else self._conformity["decision"],
            "validation_passed": (
                None
                if self._validation is None
                else all(c["passed"] for c in self._validation["checks"])
            ),
            "open_flags": [] if self._qc is None else list(self._qc["flags"]),
            "summary": text,
        }
        self._commit("decision", payload, _S.DECISION_RECORDED)
        return payload

    @_equation("EQ-MEAS-DES-001")
    @_equation("EQ-MEAS-VOI-001")
    @_equation("EQ-MEAS-VOI-002")
    @_source("REF-RAIFFA-SCHLAIFER-1961", where=None, relation="background")
    def propose_next(
        self,
        *,
        prior_mean: float,
        prior_variance: float,
        repeat_variance: float,
        shared_offset_variance: float,
        calibration_variance: float,
        cost_per_repeat: float,
        cost_per_calibration: float,
        options: Mapping[str, tuple[int, int]],
        break_even: float = 0.0,
    ) -> dict[str, Any]:
        """Rank the next measurement options by net value of information.

        Each option is ``(repeats, calibrations)``. Repeats cannot reduce the
        shared offset; an independent calibration can, so the effective noise
        variance of an option is ``sigma^2 / n + v_offset_posterior``. The
        ranking uses the expected value of sample information minus cost,
        among options the remaining budget affords; the expected information
        gain is stored alongside. When no affordable option has a positive net
        value, the proposal is to stop.

        Args:
            prior_mean: Prior mean of the decision quantity.
            prior_variance: Its prior variance.
            repeat_variance: Variance of one repeat.
            shared_offset_variance: Variance of the shared offset.
            calibration_variance: Variance of one independent calibration.
            cost_per_repeat: Cost of one repeat.
            cost_per_calibration: Cost of one calibration.
            options: Named ``(repeats, calibrations)`` pairs; repeats at
                least 1.
            break_even: Value at which accepting and rejecting are equal.

        Returns:
            The stored proposal with a ranking and a recommendation.

        Raises:
            CampaignInputError: If an option or variance is invalid.

        References:
            [EQ-MEAS-VOI-001], [EQ-MEAS-VOI-002], [EQ-MEAS-DES-001],
            [REF-RAIFFA-SCHLAIFER-1961].

        """
        self._require("propose_next", [_S.DECISION_RECORDED])
        remaining = self.ledger().remaining_cost
        ranking: list[dict[str, Any]] = []
        try:
            if not options:
                raise ValueError("at least one option is required")
            for name, (repeats, calibrations) in options.items():
                r_eff = effective_noise_variance(
                    repeats,
                    repeat_variance,
                    shared_offset_variance,
                    calibrations=calibrations,
                    calibration_variance=calibration_variance if calibrations else None,
                )
                cost = repeats * cost_per_repeat + calibrations * cost_per_calibration
                voi = normal_value_of_information(
                    prior_mean,
                    prior_variance,
                    r_eff,
                    break_even=break_even,
                    cost=cost,
                )
                offset_after = r_eff - repeat_variance / repeats
                eig = shared_offset_information_gain(
                    prior_variance, repeat_variance, max(offset_after, 0.0), repeats
                )
                ranking.append(
                    {
                        "option": name,
                        "repeats": repeats,
                        "calibrations": calibrations,
                        "effective_noise_variance": r_eff,
                        "cost": cost,
                        "evpi": voi.evpi,
                        "evsi": voi.evsi,
                        "net_value": voi.net_value,
                        "expected_information_gain": eig,
                        "affordable": remaining is None or cost <= remaining + 1e-12,
                    }
                )
        except (ValueError, TypeError) as error:
            self._block("propose_next", str(error))
        ranking.sort(key=lambda row: -row["net_value"])
        viable = [r for r in ranking if r["affordable"] and r["net_value"] > 0.0]
        recommendation = viable[0]["option"] if viable else "stop"
        payload = {
            "ranking": ranking,
            "recommendation": recommendation,
            "remaining_cost": remaining,
            "reason": (
                "highest net value among affordable options"
                if viable
                else "no affordable option has a positive net value"
            ),
            "summary": f"recommendation: {recommendation}",
        }
        self._commit("proposal", payload, _S.NEXT_PLAN_PROPOSED)
        return payload

    # ----------------------------------------------- ledger and exceptions

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def charge(
        self, *, cost: float = 0.0, evaluations: int = 0, label: str = ""
    ) -> None:
        """Charge extra cost or model evaluations against the budget.

        Args:
            cost: Additional actual cost.
            evaluations: Model evaluations used.
            label: What was charged.

        Raises:
            CampaignBudgetError: If a limit would be exceeded; nothing is
                charged then.
            CampaignInputError: If an amount is negative.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        self._require("charge", [s for s in _S if s not in TERMINAL_STATES])
        if cost < 0.0 or evaluations < 0 or not math.isfinite(cost):
            self._block("charge", "amounts must be finite and non-negative")
        budget = self._config["budget"]
        if budget["evaluations"] is not None and (
            self._evaluations + evaluations > int(budget["evaluations"])
        ):
            self._block(
                "charge", "the evaluation budget would be exceeded", budget=True
            )
        remaining = self.ledger().remaining_cost
        if remaining is not None and cost > remaining + 1e-12:
            self._block("charge", "the cost budget would be exceeded", budget=True)
        self._commit(
            "charge",
            {
                "cost": cost,
                "evaluations": evaluations,
                "label": label,
                "summary": f"charge {label}",
            },
        )

    @_source("REF-JCGM-100-2008", where=None, relation="background")
    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def reclassify(
        self, run_ids: Sequence[str], *, to: str, reason: str
    ) -> dict[str, Any]:
        """Move held-out validation runs into the calibration set.

        The runs keep their raw records. Results that depended on the old
        roles (fit, inferences, validation, conformity) are discarded from
        the current view but stay in the record, the campaign returns to the
        quality-reviewed state, and a new validation on independent runs is
        requested.

        Args:
            run_ids: Validation runs to reclassify.
            to: ``"calibration"`` (the only allowed direction).
            reason: Why.

        Returns:
            The stored reclassification.

        Raises:
            CampaignInputError: If a run is unknown, is not a validation
                run, or the direction is not allowed.

        References:
            [REF-JCGM-100-2008], [REF-UNCERTIS-REPORTING].

        """
        self._require(
            "reclassify",
            [
                _S.QC_REVIEWED,
                _S.INFERENCE_COMPLETE,
                _S.VALIDATION_EVALUATED,
                _S.DECISION_RECORDED,
            ],
        )
        if to != "calibration" or not reason.strip():
            self._block("reclassify", "only validation -> calibration with a reason")
        bad = [r for r in run_ids if self._roles.get(r) != "validation"]
        if not run_ids or bad:
            self._block("reclassify", f"{bad or 'no runs'} are not validation runs")
        payload = {
            "run_ids": sorted(run_ids),
            "from": "validation",
            "to": to,
            "reason": reason,
            "new_validation_requested": True,
            "summary": f"{len(run_ids)} runs to {to}: {reason}",
        }
        self._commit("reclassify", payload, _S.QC_REVIEWED)
        return payload

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def fail(self, stage: str, reason: str) -> None:
        """Record a failed attempt of a stage.

        Args:
            stage: Stage that failed.
            reason: What happened.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        self._require(
            "fail",
            [
                _S.PLAN_ISSUED,
                _S.DATA_INGESTED,
                _S.QC_REVIEWED,
                _S.INFERENCE_COMPLETE,
                _S.VALIDATION_EVALUATED,
            ],
        )
        self._commit(
            "fail",
            {"stage": stage, "reason": reason, "summary": f"{stage} failed: {reason}"},
            _S.FAILED,
        )

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def retry(self) -> None:
        """Return from ``failed`` to the state the failed attempt started in.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        self._require("retry", [_S.FAILED])
        assert self._failed_from is not None
        self._commit(
            "retry",
            {"to": self._failed_from.value, "summary": "retry"},
            self._failed_from,
        )

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def declare_incomplete(self, reason: str) -> None:
        """Declare that planned data will not all arrive.

        More data can still be ingested afterwards.

        Args:
            reason: Why the plan is incomplete.

        Raises:
            CampaignInputError: If the reason is empty.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        self._require("declare_incomplete", [_S.PLAN_ISSUED, _S.DATA_INGESTED])
        if not reason.strip():
            self._block("declare_incomplete", "a reason is required")
        self._commit("incomplete", {"reason": reason, "summary": reason}, _S.INCOMPLETE)

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def close(self, reason: str) -> None:
        """Close the campaign.

        Args:
            reason: Why it closes.

        Raises:
            CampaignInputError: If the reason is empty.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        self._require(
            "close",
            [_S.DECISION_RECORDED, _S.NEXT_PLAN_PROPOSED, _S.FAILED, _S.INCOMPLETE],
        )
        if not reason.strip():
            self._block("close", "a reason is required")
        self._commit("close", {"reason": reason, "summary": reason}, _S.CLOSED)

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def abort(self, reason: str, *, by: str) -> None:
        """Abort the campaign; the record stays.

        Args:
            reason: Why it was aborted.
            by: Name of the person who aborted it.

        Raises:
            CampaignInputError: If the reason or name is empty.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        self._require("abort", [s for s in _S if s not in TERMINAL_STATES])
        if not reason.strip() or not by.strip():
            self._block("abort", "a reason and a name are required")
        self._commit(
            "abort", {"reason": reason, "by": by, "summary": reason}, _S.ABORTED
        )

    # ---------------------------------------------------------- persistence

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def evidence_sha256(self) -> str:
        """Return the hash of the evidence: plans, data and reclassifications.

        Returns:
            Hexadecimal digest over the payload hashes of every ``plan``,
            ``ingest``, ``reclassify`` and ``amend`` event, in order.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        items = [
            [e.sequence, e.kind, sha256_text(canonical_json(e.payload))]
            for e in self._events
            if e.kind in ("plan", "ingest", "reclassify", "amend")
        ]
        return sha256_text(canonical_json(items))

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def to_dict(self) -> dict[str, Any]:
        """Return the whole record as a JSON-safe mapping.

        Returns:
            Schema version, configuration and its hash, state, evidence hash,
            head of the event chain and the events.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        return {
            "schema_version": SCHEMA_VERSION,
            "config": self._config,
            "config_sha256": self.config_sha256,
            "state": self._state.value,
            "evidence_sha256": self.evidence_sha256(),
            "head_sha256": self.head_sha256,
            "events": [e.to_dict() for e in self._events],
        }

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def to_json(self) -> str:
        """Return the record as deterministic JSON (sorted keys, indent 2).

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        return (
            json.dumps(
                json_safe(self.to_dict()), indent=2, sort_keys=True, allow_nan=False
            )
            + "\n"
        )

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def export_record(self, path: str | Path) -> Path:
        """Write :meth:`to_json` to a file.

        Args:
            path: Destination; parent directories are created.

        Returns:
            The path written.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json(), encoding="utf-8", newline="\n")
        return target

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def export_report(self, path: str | Path) -> Path:
        """Write :meth:`to_markdown` to a file.

        Args:
            path: Destination; parent directories are created.

        Returns:
            The path written.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_markdown(), encoding="utf-8", newline="\n")
        return target

    @classmethod
    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def from_json(
        cls, text: str, *, registry: ModelRegistry | None = None
    ) -> ExperimentCampaign:
        """Resume a campaign from its saved record, verifying every hash.

        The configuration hash, the hash chain, each event's state change,
        the hash of every ingested raw file and the evidence hash are checked
        while the events are replayed.

        Args:
            text: JSON from :meth:`to_json`.
            registry: Optional registry; every model reference must resolve.

        Returns:
            The campaign in the saved state, ready for the next stage.

        Raises:
            CampaignIntegrityError: If the schema is unknown or any check
                fails.
            CampaignInputError: If a model is not in the registry.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        try:
            data = json.loads(text)
            config = data["config"]
            stored = data["events"]
        except (ValueError, KeyError, TypeError) as error:
            raise CampaignIntegrityError(f"unreadable record: {error}") from None
        if data.get("schema_version") != SCHEMA_VERSION:
            raise CampaignIntegrityError(
                f"unknown schema version {data.get('schema_version')!r}"
            )
        _refuse_other_fields(data, _RECORD_FIELDS, "campaign record")
        if sha256_text(canonical_json(config)) != data.get("config_sha256"):
            raise CampaignIntegrityError("configuration hash mismatch")
        budget = config["budget"]
        models = {
            role: ModelReference(m["identifier"], m["version"], m["description"])
            for role, m in config["models"].items()
        }
        sources = (
            None
            if config["sources"] is None
            else SourceGraph.from_dict(config["sources"])
        )
        campaign = cls(
            config["name"],
            objective=config["objective"],
            seed=config["seed"],
            budget=CampaignBudget(budget["cost"], budget["evaluations"]),
            constraints=config["constraints"],
            models=models,
            unit=config["unit"],
            reference_unit=config["reference_unit"],
            sources=sources,
            synthetic=config["synthetic"],
            registry=registry,
        )
        if campaign._config != config:
            raise CampaignIntegrityError("configuration does not round-trip")
        if not stored or stored[0] != campaign._events[0].to_dict():
            raise CampaignIntegrityError("first event does not match the configuration")
        for entry in stored[1:]:
            campaign._replay(entry)
        if campaign.head_sha256 != data.get("head_sha256"):
            raise CampaignIntegrityError("head hash mismatch")
        if campaign.evidence_sha256() != data.get("evidence_sha256"):
            raise CampaignIntegrityError("evidence hash mismatch")
        if campaign._state.value != data.get("state"):
            raise CampaignIntegrityError("saved state differs from the replayed state")
        return campaign

    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def _replay(self, entry: Mapping[str, Any]) -> None:
        """Verify one saved event and apply it.

        Args:
            entry: Saved event mapping.

        Raises:
            CampaignIntegrityError: If the chain, the hash, the state change
                or a raw-file hash is wrong.

        References:
            [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

        """
        _refuse_other_fields(entry, _EVENT_FIELDS, "event")
        try:
            event = CampaignEvent(
                int(entry["sequence"]),
                str(entry["kind"]),
                str(entry["state_before"]),
                str(entry["state_after"]),
                entry["payload"],
                str(entry["previous_sha256"]),
                str(entry["event_sha256"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise CampaignIntegrityError(f"malformed event: {error}") from None
        if event.sequence != len(self._events):
            raise CampaignIntegrityError(f"event {event.sequence} is out of order")
        if event.previous_sha256 != self.head_sha256:
            raise CampaignIntegrityError(f"event {event.sequence}: broken hash chain")
        digest = _event_hash(
            event.sequence,
            event.kind,
            event.state_before,
            event.state_after,
            event.payload,
            event.previous_sha256,
        )
        if digest != event.event_sha256:
            raise CampaignIntegrityError(f"event {event.sequence}: hash mismatch")
        if event.state_before != self._state.value:
            raise CampaignIntegrityError(f"event {event.sequence}: wrong state")
        after = CampaignState(event.state_after)
        if after != self._state and after not in TRANSITIONS[self._state]:
            raise CampaignIntegrityError(f"event {event.sequence}: illegal transition")
        if event.kind == "ingest" and (
            sha256_text(event.payload["raw_csv"]) != event.payload["content_sha256"]
        ):
            raise CampaignIntegrityError(
                f"event {event.sequence}: raw data hash mismatch"
            )
        if event.kind == "ingest" and "dataset" in event.payload:
            try:
                check_dataset_record(
                    event.payload,
                    config_sha256=self.config_sha256,
                    synthetic=bool(self._config["synthetic"]),
                )
            except (KeyError, TypeError, ValueError, OSError) as error:
                raise CampaignIntegrityError(
                    f"event {event.sequence}: dataset record: {error}"
                ) from None
        if event.kind in ("bayes", "design_search"):
            self._verify_derived(event)
        self._events.append(event)
        self._apply(event)

    @_equation("EQ-WF-CAMPAIGN-003")
    def _verify_derived(self, event: CampaignEvent) -> None:
        """Recompute a Bayesian or design-search event from its stored inputs.

        Args:
            event: The saved event, not yet applied.

        Raises:
            CampaignIntegrityError: If the inputs cannot be recomputed or a
                stored number differs from the recomputed one by more than a
                relative ``1e-9``.

        References:
            [EQ-WF-CAMPAIGN-003].

        """
        payload = event.payload
        try:
            if event.kind == "bayes":
                again = self._bayes_posterior(payload["inputs"])
            else:
                again = self._search_ranking(payload["inputs"])
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise CampaignIntegrityError(
                f"event {event.sequence}: {event.kind} cannot be recomputed: {error}"
            ) from None
        fresh = json.loads(canonical_json(again))
        if not _same_numbers({k: payload.get(k) for k in fresh}, fresh):
            raise CampaignIntegrityError(
                f"event {event.sequence}: {event.kind} differs from its recomputation"
            )

    # --------------------------------------------------------------- report

    @_source(
        "REF-JCGM-100-2008",
        where="Section 7.2.6",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (www.bipm.org).",
    )
    @_source(
        "REF-UNCERTIS-REPORTING",
        where="docs/references.md#ref-uncertis-reporting",
        relation="background",
    )
    def to_markdown(self) -> str:
        """Return the campaign report as Markdown.

        Failures, flags and unfavourable results come first; estimates are
        rounded to the two significant digits of their uncertainty.

        Returns:
            Markdown text.

        References:
            [REF-JCGM-100-2008, Section 7.2.6], [REF-UNCERTIS-REPORTING].

        """
        cfg = self._config
        unit, ref_unit = cfg["unit"], cfg["reference_unit"]
        led = self.ledger()
        lines = [f"# Campaign report: {cfg['name']}", ""]
        if cfg["synthetic"]:
            lines += [
                "**Synthetic case.** Every number is invented for demonstration.",
                "",
            ]
        lines += [
            f"State: **{self._state.value}**. Events: {len(self._events)}; "
            f"head `{self.head_sha256[:12]}`; configuration "
            f"`{self.config_sha256[:12]}`; evidence `{self.evidence_sha256()[:12]}`.",
            "",
        ]
        findings = self._findings()
        lines += ["## Findings that need attention", ""]
        lines += [f"- {f}" for f in findings] if findings else ["- none recorded"]
        lines += [""]
        lines += [
            "## Run sheet",
            "",
            "| Plan | Protocol | Runs | Order | Status | Planned cost |",
        ]
        lines += ["|---|---:|---:|---|---|---:|"]
        for plan_id, plan in self._plans.items():
            order = "randomized" if plan["randomized"] else "standard"
            lines.append(
                f"| {plan_id} | v{plan['protocol_version']} | {len(plan['runs'])} | "
                f"{order} | {self.plan_status(plan_id)} | {plan['planned_cost']:.4g} |"
            )
        lines += [
            "",
            f"Runs planned {led.runs_planned}, performed {led.runs_performed}; "
            f"independent units {led.independent_units}; planned cost "
            f"{led.planned_cost:.4g}, actual {led.actual_cost:.4g}; model "
            f"evaluations {led.evaluations}; failed attempts {led.failed_attempts}; "
            f"refused inputs {led.blocked_attempts}; child seeds "
            + (
                ", ".join(f"{k}={v}" for k, v in sorted(led.child_seeds.items()))
                or "none"
            )
            + ".",
            "",
        ]
        if self._feasibility is not None:
            lines += ["## Feasibility", ""]
            for row in self._feasibility["targets"]:
                what = f"n = {row['n']}" if row["feasible"] else "infeasible"
                lines.append(
                    f"- target u = {row['target_u']:g}: {what} (floor "
                    f"{self._feasibility['floor_u']:g})"
                )
            lines.append("")
        if self._qc is not None:
            lines += self._qc_lines()
        lines += self._fit_lines(unit, ref_unit)
        lines += self._result_lines(ref_unit)
        lines += self._bayes_lines()
        if self._sources is not None:
            lines += self._source_lines()
        lines += [
            "## History",
            "",
            "| # | Event | State after | Note |",
            "|---:|---|---|---|",
        ]
        for h in self._history:
            note = str(h["summary"]).replace("|", "/")
            lines.append(f"| {h['sequence']} | {h['kind']} | {h['to']} | {note} |")
        lines += [
            "",
            "Physical runs, hardware and approvals stay with people; this record "
            "states only what data were ingested.",
            "",
        ]
        return "\n".join(lines)

    @_source("REF-JCGM-106-2012", where=None, relation="background")
    def _findings(self) -> list[str]:
        """Return the unfavourable or open items, as sentences.

        References:
            [REF-JCGM-106-2012]. No mathematical equation is evaluated.

        """
        out: list[str] = []
        for plan_id in self._plans:
            status = self.plan_status(plan_id)
            if status != "performed":
                out.append(f"plan {plan_id} is {status}")
        if self._qc is not None:
            out += list(self._qc["flags"])
        for method, fit in self._fits.items():
            out += [f"{method}: {w}" for w in fit["warnings"]]
        for inference in self._inferences:
            out += [f"{inference['label']}: {w}" for w in inference["warnings"]]
        if self._validation is not None:
            out += [
                f"held-out level {c['reference']:g}: |normalized error| "
                f"{abs(c['normalized_error']):.3g} exceeds {c['limit']:g}"
                for c in self._validation["checks"]
                if not c["passed"]
            ]
            out += list(self._validation["warnings"])
        if self._conformity is not None and self._conformity["decision"] != "accept":
            out.append(f"conformity decision: {self._conformity['decision']}")
        if self._pending_validation:
            out.append(f"{self._pending_validation} new validation request(s) open")
        if self._failed:
            out.append(f"{self._failed} failed attempt(s)")
        if self._blocked:
            out.append(f"{self._blocked} input refusal(s), see the history")
        if self._closing is not None:
            out.append(f"{self._closing['kind']}: {self._closing['reason']}")
        return out

    @_source("REF-ISO-IEC-17025-2017", where=None, relation="background")
    def _qc_lines(self) -> list[str]:
        """Return the quality-review and equipment section.

        References:
            [REF-ISO-IEC-17025-2017]. No mathematical equation is evaluated.

        """
        qc = self._qc
        assert qc is not None
        lines = [
            "## Quality review and equipment",
            "",
            f"{qc['n_complete']} of {qc['n_records']} records usable "
            f"({qc['complete_fraction']:.1%}); statuses "
            + ", ".join(f"{k}: {v}" for k, v in sorted(qc["status_counts"].items()))
            + ".",
            "",
        ]
        for e in qc["excluded"]:
            lines.append(
                f"- excluded `{e['record_id']}` ({e['run_id']}): {e['reason']}"
            )
        cert = qc["certificate"]
        if cert is not None:
            lines.append(
                f"- equipment {cert['instrument_id']} on {cert['when']}: "
                f"**{cert['state']}**"
            )
            lines += [f"  - {p}" for p in cert["problems"]]
        return [*lines, ""]

    @_source("REF-JCGM-100-2008", where="Section 7.2.6", relation="background")
    def _fit_lines(self, unit: str, ref_unit: str) -> list[str]:
        """Return the calibration section with coefficients and residuals.

        References:
            [REF-JCGM-100-2008, Section 7.2.6]. No mathematical equation is
            evaluated.

        """
        if not self._fits:
            return []
        lines = [
            f"## Calibration (indication in {unit}, reference in {ref_unit})",
            "",
            "| Method | Slope | Intercept | Convention | Outcome | n |",
            "|---|---:|---:|---|---|---:|",
        ]
        for method, rec in self._fits.items():
            f = rec["fit"]
            cells = []
            for value, u in (
                (f["slope"], f["u_slope"]),
                (f["intercept"], f["u_intercept"]),
            ):
                if u is None:
                    cells.append(f"{value:.6g}")
                else:
                    v_text, u_text = round_to_uncertainty(value, u)
                    cells.append(f"{v_text} ± {u_text}")
            mark = " (primary)" if method == self._primary else ""
            lines.append(
                f"| {method}{mark} | {cells[0]} | {cells[1]} | "
                f"{f['standard_error_convention']} | {rec['outcome']} | {rec['n']} |"
            )
        if self._primary is not None:
            rows = self._fits[self._primary]["residuals"]
            sessions: dict[str, list[float]] = {}
            for r in rows:
                sessions.setdefault(r["session"] or "-", []).append(r["residual"])
            lines += ["", "Residuals of the primary fit by session:", ""]
            for name, values in sorted(sessions.items()):
                mean = math.fsum(values) / len(values)
                lines.append(f"- {name}: n = {len(values)}, mean {mean:+.3g} {unit}")
        return [*lines, ""]

    @_source("REF-JCGM-106-2012", where=None, relation="background")
    def _result_lines(self, ref_unit: str) -> list[str]:
        """Return the inference, validation, decision and proposal sections.

        References:
            [REF-JCGM-106-2012]. No mathematical equation is evaluated.

        """
        lines: list[str] = []
        for inf in self._inferences:
            x_text, u_text = round_to_uncertainty(inf["x"], inf["u_combined"])
            lines.append(
                f"- **{inf['label']}**: {x_text} ± {u_text} {ref_unit} "
                f"(combined standard uncertainty; first order from the fit "
                f"{inf['u_first_order']:.4g}, shared offset "
                f"{inf['u_reference_offset']:g})"
            )
        if lines:
            lines = ["## Inference", "", *lines, ""]
        if self._validation is not None:
            v = self._validation
            lines += [
                "## Validation",
                "",
                "| Reference | n | Predicted | Normalized error | Limit | Result |",
                "|---:|---:|---:|---:|---:|---|",
            ]
            for c in v["checks"]:
                result = "passed" if c["passed"] else "FAILED"
                if c["extrapolation"]:
                    result += " (extrapolation)"
                lines.append(
                    f"| {c['reference']:g} | {c['n']} | {c['predicted']:.4g} | "
                    f"{c['normalized_error']:+.3f} | {c['limit']:g} | {result} |"
                )
            lines.append("")
        if self._conformity is not None:
            c = self._conformity
            risk = "none" if c["specific_risk"] is None else f"{c['specific_risk']:.4g}"
            lines += [
                "## Conformity",
                "",
                f"Decision **{c['decision']}** on {c['source']}: conformance "
                f"probability {c['conformance_probability']:.4g}, specific risk "
                f"{risk}; accept at p >= {c['accept_threshold']:g}, reject at "
                f"p <= {c['reject_threshold']:g}; evidence status: "
                f"{c['evidence_status']}.",
                "",
            ]
        for d in self._decisions:
            lines += [f"Decision by {d['decided_by']}: {d['text']}", ""]
        for p in self._proposals:
            lines += [
                "## Next measurement",
                "",
                "| Option | Cost | EVSI | Net value | EIG (nats) | Affordable |",
                "|---|---:|---:|---:|---:|---|",
            ]
            for row in p["ranking"]:
                lines.append(
                    f"| {row['option']} | {row['cost']:.4g} | {row['evsi']:.6f} | "
                    f"{row['net_value']:.6f} | "
                    f"{row['expected_information_gain']:.4f} | "
                    f"{'yes' if row['affordable'] else 'no'} |"
                )
            lines += [
                "",
                f"Recommendation: **{p['recommendation']}** ({p['reason']}).",
                "",
            ]
        return lines

    @_equation("EQ-WF-CAMPAIGN-001")
    @_equation("EQ-WF-CAMPAIGN-002")
    def _bayes_lines(self) -> list[str]:
        """Return the Bayesian posterior and design-search sections.

        References:
            [EQ-WF-CAMPAIGN-001], [EQ-WF-CAMPAIGN-002].

        """
        lines: list[str] = []
        for post in self._bayes:
            p = post["posterior"]
            f = post["frequentist"]
            pr = post["inputs"]
            level = f"{post['interval_probability']:.0%}"
            lines += [
                f"## Bayesian calibration: {post['label']}",
                "",
                f"Prior: mean ({pr['prior_mean'][0]:g}, {pr['prior_mean'][1]:g}), "
                f"scale diagonal ({pr['prior_scale'][0][0]:g}, "
                f"{pr['prior_scale'][1][1]:g}), noise-variance shape "
                f"{pr['prior_shape']:g} and rate {pr['prior_rate']:g}; "
                f"{post['n']} calibration records.",
                "",
                f"| Coefficient | Posterior mean | Posterior sd | {level} interval "
                "| Least squares |",
                "|---|---:|---:|---|---:|",
            ]
            for i, name in enumerate(("intercept", "slope")):
                low, high = post[f"{name}_interval"]
                lines.append(
                    f"| {name} | {p['mean'][i]:.6g} | "
                    f"{math.sqrt(post['covariance'][i][i]):.4g} | "
                    f"[{low:.6g}, {high:.6g}] | {f[name]:.6g} |"
                )
            lines += [
                "",
                f"The prior carries {post['prior_weight']:.3g} of the data "
                "precision (trace ratio); the posterior mean differs from "
                f"least squares by {f['intercept_difference']:+.3g} and "
                f"{f['slope_difference']:+.3g}.",
                "",
            ]
        for found in self._searches:
            lines += [
                f"## Design search: {found['label']}",
                "",
                f"Criterion {found['inputs']['criterion']}; plug-in noise "
                f"variance {found['noise_variance_used']:.4g} "
                f"({found['noise_variance_source']}).",
                "",
                "| Rank | Level | Information gain (nats) | Goal variance | "
                "Affordable |",
                "|---:|---:|---:|---:|---|",
            ]
            for row in found["ranking"]:
                goal_text = (
                    "-"
                    if row["goal_variance"] is None
                    else f"{row['goal_variance']:.4g}"
                )
                lines.append(
                    f"| {row['rank']} | {row['level']:g} | "
                    f"{row['information_gain']:.4f} | {goal_text} | "
                    f"{'yes' if row['affordable'] else 'no'} |"
                )
            choice = (
                "stop (" + found["reason"] + ")"
                if found["chosen"] is None
                else f"level {found['chosen']:g}"
            )
            lines += ["", f"Chosen: **{choice}**.", ""]
        return lines

    @_equation("EQ-MEAS-SRC-001")
    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def _source_lines(self) -> list[str]:
        """Return the source table and covariance of the observation model.

        References:
            [EQ-MEAS-SRC-001], [REF-JCGM-100-2008].

        """
        graph = self._sources
        assert graph is not None
        ids = graph.observation_ids
        cov = graph.covariance()
        lines = [
            "## Sources and covariance",
            "",
            "| Source | Standard uncertainty | Scope |",
            "|---|---:|---|",
        ]
        lines += [
            f"| {s.source_id} | {s.standard_uncertainty:.4g} | {s.scope.value} |"
            for s in graph.sources
        ]
        lines += ["", "| | " + " | ".join(ids) + " |", "|---|" + "---:|" * len(ids)]
        for name, row in zip(ids, cov, strict=True):
            lines.append(f"| {name} | " + " | ".join(f"{v:.4g}" for v in row) + " |")
        return [*lines, ""]


@_equation("EQ-WF-CAMPAIGN-003")
def _same_numbers(a: Any, b: Any) -> bool:
    """Return whether two JSON-like values agree to a relative ``1e-9``.

    Args:
        a: First value (mappings, lists, numbers, text, ``None``).
        b: Second value.

    Returns:
        ``True`` if the structure is equal and every pair of numbers is
        equal within ``rel_tol=1e-9`` and ``abs_tol=1e-12``.

    References:
        [EQ-WF-CAMPAIGN-003]. No other equation is evaluated.

    """
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(_same_numbers(a[k], b[k]) for k in a)
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        return len(a) == len(b) and all(
            _same_numbers(x, y) for x, y in zip(a, b, strict=True)
        )
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return bool(a == b)
    if isinstance(a, int | float) and isinstance(b, int | float):
        return bool(a == b or math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12))
    return bool(a == b)


@_equation("EQ-STAT-007")
def _pearson(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the Pearson correlation of two equal-length sequences.

    Args:
        a: First sequence (not constant).
        b: Second sequence (not constant).

    Returns:
        The correlation.

    References:
        [EQ-STAT-007].

    """
    n = len(a)
    ma, mb = math.fsum(a) / n, math.fsum(b) / n
    saa = math.fsum((x - ma) ** 2 for x in a)
    sbb = math.fsum((y - mb) ** 2 for y in b)
    sab = math.fsum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True))
    return sab / math.sqrt(saa * sbb)
