"""Observation batches, design candidates and result evidence as plain records.

Three immutable records name what an inverse problem, an experimental design
and a result report must agree on, without importing any of them:

- :class:`ObservationBatch`: aligned observation identifiers, values (``None``
  for a missing value, never zero), units, source identifiers, a censoring
  mask, an optional dense covariance and provenance identifiers. Restricting
  or reordering a batch subsets every aligned field and takes the principal
  submatrix of the covariance [EQ-MEAS-OBS-004], [EQ-MEAS-OBS-005].
- :class:`DesignCandidate`: the controlled factors, instruments, timing,
  independent experimental units, resources, constraints and cost of one
  proposed design, with the executed settings kept separate from the proposed
  ones.
- :class:`ResultEvidence`: the method and semantic kind of a result with its
  assumptions, valid scope, status, diagnostics, evaluation counts, numerical
  error, data identifiers and hash, seed lineage, algorithm version,
  references and warnings.

Every record has a canonical JSON form (sorted keys, no whitespace, no
``NaN``, a schema version) and a SHA-256 digest of that text, and is rebuilt
by ``from_json``, which refuses an unknown schema version. Only data is
stored: no callable, no pickle [EQ-MEAS-OBS-005].

Experimental (unreleased; ADR-0170).

References:
    [REF-NIST-FIPS-180-4], [REF-JCGM-100-2008]. Equation [EQ-MEAS-OBS-005].

"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import nonempty_text as _text
from uncertis.core.observation_protocols import CovarianceLike
from uncertis.core.units import unit as lookup_unit
from uncertis.core.validation import require_finite_real

__all__ = [
    "RECORD_SCHEMA_VERSION",
    "DesignCandidate",
    "ObservationBatch",
    "ResultEvidence",
    "canonical_json",
    "sha256_digest",
]

RECORD_SCHEMA_VERSION = 1

_RECORD_FIELDS: dict[str, tuple[str, ...]] = {
    "ObservationBatch": (
        "kind",
        "schema_version",
        "batch_id",
        "observation_ids",
        "values",
        "units",
        "source_ids",
        "censored",
        "covariance",
        "provenance_ids",
    ),
    "DesignCandidate": (
        "kind",
        "schema_version",
        "candidate_id",
        "factors",
        "instrument_ids",
        "calibration_ids",
        "timing",
        "independent_units",
        "resources",
        "constraints",
        "cost",
        "executed",
    ),
    "ResultEvidence": (
        "kind",
        "schema_version",
        "result_id",
        "method",
        "semantic_kind",
        "assumptions",
        "valid_scope",
        "status",
        "diagnostics",
        "model_evaluations",
        "cost",
        "numerical_error",
        "data_ids",
        "data_hash",
        "seed_lineage",
        "algorithm_version",
        "references",
        "warnings",
    ),
}
"""Schema version written into every canonical record."""

_SYMMETRY_TOLERANCE = 1e-12


@_equation("EQ-MEAS-OBS-005")
@_scientific_method(
    "uncertis.canonical_json", operation="core.serialization.canonical_text"
)
def canonical_json(value: Any) -> str:
    """Return the canonical JSON text of plain data.

    Keys are sorted, separators carry no whitespace, non-ASCII text is kept
    as written, tuples become arrays and ``NaN`` or infinity is refused.

    Args:
        value: Nested mappings with text keys, sequences, text, numbers,
            booleans and ``None``.

    Returns:
        The canonical text.

    Raises:
        ValueError: If a number is not finite.
        TypeError: If a value is not plain data.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


@_equation("EQ-MEAS-OBS-005")
@_source(
    "REF-NIST-FIPS-180-4",
    where="Section 6.2",
    review="locator_checked",
    relation="background",
)
@_scientific_method("uncertis.sha256_digest", operation="core.evidence.text_digest")
def sha256_digest(text: str) -> str:
    """Return ``"sha256:<hex>"`` of UTF-8 text.

    Args:
        text: The text to hash.

    Returns:
        The digest string.

    References:
        [REF-NIST-FIPS-180-4], [EQ-MEAS-OBS-005]. No mathematical equation is
        evaluated.

    """
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


@_equation("EQ-MEAS-OBS-005")
def _texts(values: Sequence[str], name: str) -> tuple[str, ...]:
    """Return a tuple of text items, refusing a bare string.

    Args:
        values: Sequence of text items.
        name: Field name for the message.

    Returns:
        The items as a tuple.

    Raises:
        TypeError: If ``values`` is a single string or an item is not text.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    if isinstance(values, str):
        raise TypeError(f"{name} must be a sequence of text, not one string")
    items = tuple(values)
    if not all(isinstance(item, str) for item in items):
        raise TypeError(f"{name} must contain only text")
    return items


@_equation("EQ-MEAS-OBS-005")
def _plain(value: Mapping[str, Any], name: str) -> dict[str, Any]:
    """Copy a mapping after checking that it is canonical-JSON data.

    Args:
        value: Mapping with text keys.
        name: Field name for the message.

    Returns:
        A plain dictionary.

    Raises:
        ValueError: If a key is not text or a value is not finite plain data.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    result = dict(value)
    if not all(isinstance(key, str) for key in result):
        raise ValueError(f"{name} keys must be text")
    try:
        canonical_json(result)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} is not plain finite JSON data: {error}") from None
    return result


@_equation("EQ-MEAS-OBS-005")
def _check_version(document: Mapping[str, Any], kind: str) -> None:
    """Refuse a document of another kind or schema version.

    Args:
        document: Parsed canonical record.
        kind: Expected record kind.

    Raises:
        ValueError: If the kind or schema version differs.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    if document.get("kind") != kind:
        raise ValueError(f"document is not a {kind} record")
    version = document.get("schema_version")
    if version != RECORD_SCHEMA_VERSION:
        raise ValueError(
            f"unknown {kind} schema version {version!r}; no migration is defined"
        )


@_equation("EQ-MEAS-OBS-005")
def _check_fields(document: Mapping[str, Any], kind: str) -> None:
    """Refuse a document with unknown or missing fields.

    The fields outside the canonical record are not covered by its digest, so
    they are refused rather than ignored; a missing field is named instead of
    surfacing as a bare ``KeyError``.

    Args:
        document: Parsed canonical record whose kind and version were checked.
        kind: Record kind, a key of ``_RECORD_FIELDS``.

    Raises:
        ValueError: If a field is unknown or missing.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    expected = set(_RECORD_FIELDS[kind])
    present = set(document)
    unknown = sorted(present - expected)
    if unknown:
        raise ValueError(f"unknown field(s) {unknown} in {kind} record")
    missing = [name for name in _RECORD_FIELDS[kind] if name not in present]
    if missing:
        raise ValueError(f"missing field(s) {missing} in {kind} record")


@_equation("EQ-MEAS-OBS-004")
def _exact_value(value: Any, ids: Sequence[str], index: int) -> float:
    """Return a finite real value as a float, refusing a rounded integer.

    Args:
        value: Observation value.
        ids: Observation identifiers, for the message.
        index: Position of the value.

    Returns:
        The value as a float.

    Raises:
        ValueError: If an integer is not exactly representable as a float, or
            the value is not a finite real number.

    References:
        [EQ-MEAS-OBS-004]. No mathematical equation is evaluated.

    """
    if isinstance(value, int) and not isinstance(value, bool):
        label = ids[index] if index < len(ids) else index
        try:
            exact = float(value) == value
        except OverflowError:
            exact = False
        if not exact:
            raise ValueError(
                f"values[{index}] (observation {label!r}) is the integer "
                f"{value}, which a double cannot hold exactly"
            )
    return require_finite_real(value, name="value")


@_equation("EQ-MEAS-OBS-001")
def dense_covariance(
    covariance: CovarianceLike | Sequence[Sequence[float]],
) -> tuple[tuple[float, ...], ...]:
    """Return a dense covariance as a tuple of float rows.

    Args:
        covariance: A covariance object with ``to_dense`` or explicit rows.

    Returns:
        The rows as floats.

    References:
        [EQ-MEAS-OBS-001]. No mathematical equation is evaluated.

    """
    rows = covariance.to_dense() if hasattr(covariance, "to_dense") else covariance
    return tuple(tuple(float(x) for x in row) for row in rows)


@dataclass(frozen=True)
class ObservationBatch:
    """Aligned observations with units, sources, covariance and provenance.

    Attributes:
        batch_id: Identifier of the batch.
        observation_ids: Unique stable identifiers, in order.
        values: One value per identifier; ``None`` is a missing value.
        units: Registered unit symbol per observation.
        source_ids: Per observation, the identifiers of the measurement
            sources it depends on.
        censored: Per observation, whether the value is a censoring limit
            rather than an exact value.
        covariance: Dense covariance of the observations in the same order,
            or ``None`` when no covariance is declared.
        provenance_ids: Identifiers of the provenance nodes that produced the
            batch.

    References:
        [EQ-MEAS-OBS-004], [EQ-MEAS-OBS-005]. No mathematical equation is
        evaluated.

    """

    batch_id: str
    observation_ids: tuple[str, ...]
    values: tuple[float | None, ...]
    units: tuple[str, ...]
    source_ids: tuple[tuple[str, ...], ...] = ()
    censored: tuple[bool, ...] = ()
    covariance: tuple[tuple[float, ...], ...] | None = None
    provenance_ids: tuple[str, ...] = ()

    @_equation("EQ-MEAS-OBS-004")
    def __post_init__(self) -> None:
        """Validate lengths, identifiers, units, values and covariance.

        Raises:
            ValueError: If the fields are not aligned, an identifier repeats,
                a unit is unregistered, a value is not finite, or the
                covariance is not a symmetric square matrix with nonnegative
                diagonal.

        References:
            [EQ-MEAS-OBS-004]. No mathematical equation is evaluated.

        """
        _text(self.batch_id, "batch_id")
        n = len(self.observation_ids)
        ids = _texts(self.observation_ids, "observation_ids")
        if len(set(ids)) != n:
            raise ValueError("observation_ids must be unique")
        if not all(ids):
            raise ValueError("observation_ids must be nonempty")
        object.__setattr__(self, "observation_ids", ids)
        values = tuple(
            None if v is None else _exact_value(v, self.observation_ids, i)
            for i, v in enumerate(self.values)
        )
        object.__setattr__(self, "values", values)
        units = _texts(self.units, "units")
        object.__setattr__(self, "units", units)
        sources = self.source_ids or tuple(() for _ in range(n))
        sources = tuple(_texts(group, "source_ids") for group in sources)
        object.__setattr__(self, "source_ids", sources)
        mask = self.censored or tuple(False for _ in range(n))
        object.__setattr__(self, "censored", tuple(bool(c) for c in mask))
        object.__setattr__(
            self, "provenance_ids", _texts(self.provenance_ids, "provenance_ids")
        )
        for name, field_value in (
            ("values", values),
            ("units", units),
            ("source_ids", sources),
            ("censored", self.censored),
        ):
            if len(field_value) != n:
                raise ValueError(f"{name} has {len(field_value)} items, expected {n}")
        for symbol in set(units):
            try:
                lookup_unit(symbol)
            except KeyError as error:
                raise ValueError(error.args[0]) from None
        for value, flag in zip(values, self.censored, strict=True):
            if value is None and flag:
                raise ValueError("a missing value cannot be censored")
        if self.covariance is not None:
            rows = dense_covariance(self.covariance)
            object.__setattr__(self, "covariance", rows)
            self._check_covariance(rows)

    @_equation("EQ-MEAS-OBS-004")
    def _check_covariance(self, rows: tuple[tuple[float, ...], ...]) -> None:
        """Check the covariance shape, finiteness, symmetry and diagonal.

        Args:
            rows: The dense covariance.

        Raises:
            ValueError: If it is not a symmetric ``n x n`` matrix with a
                nonnegative diagonal.

        References:
            [EQ-MEAS-OBS-004]. No mathematical equation is evaluated.

        """
        n = len(self.observation_ids)
        if len(rows) != n or any(len(row) != n for row in rows):
            raise ValueError(f"covariance must be {n} x {n}")
        if not all(math.isfinite(x) for row in rows for x in row):
            raise ValueError("covariance entries must be finite")
        scale = max((abs(x) for row in rows for x in row), default=0.0)
        for i in range(n):
            if rows[i][i] < 0.0:
                raise ValueError("covariance diagonal must be nonnegative")
            for j in range(i):
                if abs(rows[i][j] - rows[j][i]) > _SYMMETRY_TOLERANCE * max(scale, 1.0):
                    raise ValueError("covariance must be symmetric")

    @classmethod
    @_equation("EQ-MEAS-OBS-001")
    def from_covariance_like(
        cls,
        batch_id: str,
        observation_ids: Sequence[str],
        values: Sequence[float | None],
        units: Sequence[str],
        covariance: CovarianceLike,
        **fields: Any,
    ) -> ObservationBatch:
        """Build a batch whose covariance comes from a covariance object.

        Args:
            batch_id: Identifier of the batch.
            observation_ids: Unique identifiers.
            values: Values, ``None`` for missing.
            units: Registered unit symbols.
            covariance: An object with ``to_dense``.
            **fields: Other fields (``source_ids``, ``censored``,
                ``provenance_ids``).

        Returns:
            The batch with the dense covariance stored.

        References:
            [EQ-MEAS-OBS-001]. No mathematical equation is evaluated.

        """
        return cls(
            batch_id,
            tuple(observation_ids),
            tuple(values),
            tuple(units),
            covariance=dense_covariance(covariance),
            **fields,
        )

    @_equation("EQ-MEAS-OBS-004")
    def restrict(self, ids: Sequence[str]) -> ObservationBatch:
        """Return the batch restricted and ordered to the listed identifiers.

        Every aligned field is subset in the listed order and the covariance
        becomes the principal submatrix ``Sigma[I, I]``, the marginal of the
        kept observations [EQ-MEAS-OBS-004].

        Args:
            ids: Distinct identifiers of the batch.

        Returns:
            The restricted batch.

        Raises:
            ValueError: If an identifier is unknown or repeated.

        References:
            [EQ-MEAS-OBS-004]. No mathematical equation is evaluated.

        """
        index = {oid: i for i, oid in enumerate(self.observation_ids)}
        chosen = tuple(ids)
        if len(set(chosen)) != len(chosen):
            raise ValueError("restriction identifiers must be distinct")
        unknown = [oid for oid in chosen if oid not in index]
        if unknown:
            raise ValueError(f"unknown observation ids: {unknown}")
        pos = [index[oid] for oid in chosen]
        cov = (
            None
            if self.covariance is None
            else tuple(tuple(self.covariance[i][j] for j in pos) for i in pos)
        )
        return ObservationBatch(
            self.batch_id,
            chosen,
            tuple(self.values[i] for i in pos),
            tuple(self.units[i] for i in pos),
            tuple(self.source_ids[i] for i in pos),
            tuple(self.censored[i] for i in pos),
            cov,
            self.provenance_ids,
        )

    @_equation("EQ-MEAS-OBS-005")
    def as_dict(self) -> dict[str, Any]:
        """Return the record as plain data with its kind and schema version.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        return {
            "kind": "ObservationBatch",
            "schema_version": RECORD_SCHEMA_VERSION,
            "batch_id": self.batch_id,
            "observation_ids": list(self.observation_ids),
            "values": list(self.values),
            "units": list(self.units),
            "source_ids": [list(group) for group in self.source_ids],
            "censored": list(self.censored),
            "covariance": (
                None if self.covariance is None else [list(r) for r in self.covariance]
            ),
            "provenance_ids": list(self.provenance_ids),
        }

    @_equation("EQ-MEAS-OBS-005")
    def canonical_json(self) -> str:
        """Return the canonical JSON text.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        return canonical_json(self.as_dict())

    @_equation("EQ-MEAS-OBS-005")
    def digest(self) -> str:
        """Return the SHA-256 digest of the canonical JSON.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        return sha256_digest(self.canonical_json())

    @classmethod
    @_equation("EQ-MEAS-OBS-005")
    def from_json(cls, text: str) -> ObservationBatch:
        """Rebuild a batch from canonical JSON.

        Args:
            text: JSON from :meth:`canonical_json`.

        Returns:
            The batch.

        Raises:
            ValueError: If the kind or schema version is unknown, or a field
                is unknown or missing.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        doc = json.loads(text)
        _check_version(doc, "ObservationBatch")
        _check_fields(doc, "ObservationBatch")
        cov = doc["covariance"]
        return cls(
            doc["batch_id"],
            tuple(doc["observation_ids"]),
            tuple(doc["values"]),
            tuple(doc["units"]),
            tuple(tuple(g) for g in doc["source_ids"]),
            tuple(doc["censored"]),
            None if cov is None else tuple(tuple(r) for r in cov),
            tuple(doc["provenance_ids"]),
        )


@dataclass(frozen=True)
class DesignCandidate:
    """One proposed experimental design, apart from what was executed.

    Attributes:
        candidate_id: Identifier of the candidate.
        factors: Controlled factor settings as proposed (numbers or text).
        instrument_ids: Instruments the design uses.
        calibration_ids: Calibrations the design relies on.
        timing: Planned times in seconds from the campaign epoch.
        independent_units: Number of independent experimental units; repeated
            readings of one unit do not add to it.
        resources: Resource requirements by name (hours, samples, ...).
        constraints: Text of the constraints the candidate satisfies.
        cost: Total cost in the currency of the study, nonnegative.
        executed: Settings actually executed, or ``None`` if not run yet.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """

    candidate_id: str
    factors: Mapping[str, Any] = field(default_factory=dict)
    instrument_ids: tuple[str, ...] = ()
    calibration_ids: tuple[str, ...] = ()
    timing: tuple[float, ...] = ()
    independent_units: int = 1
    resources: Mapping[str, float] = field(default_factory=dict)
    constraints: tuple[str, ...] = ()
    cost: float = 0.0
    executed: Mapping[str, Any] | None = None

    @_equation("EQ-MEAS-OBS-005")
    def __post_init__(self) -> None:
        """Validate and normalize every field.

        Raises:
            ValueError: If the identifier is empty, a number is not finite,
                the cost or a resource is negative, or the unit count is not
                a positive integer.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        _text(self.candidate_id, "candidate_id")
        object.__setattr__(self, "factors", _plain(self.factors, "factors"))
        object.__setattr__(
            self, "instrument_ids", _texts(self.instrument_ids, "instrument_ids")
        )
        object.__setattr__(
            self, "calibration_ids", _texts(self.calibration_ids, "calibration_ids")
        )
        object.__setattr__(
            self,
            "timing",
            tuple(require_finite_real(t, name="timing") for t in self.timing),
        )
        if (
            isinstance(self.independent_units, bool)
            or not isinstance(self.independent_units, int)
            or self.independent_units < 1
        ):
            raise ValueError("independent_units must be a positive integer")
        resources = {
            k: require_finite_real(v, name=f"resource {k}")
            for k, v in self.resources.items()
        }
        if any(v < 0.0 for v in resources.values()):
            raise ValueError("resources must be nonnegative")
        object.__setattr__(self, "resources", resources)
        object.__setattr__(self, "constraints", _texts(self.constraints, "constraints"))
        object.__setattr__(self, "cost", require_finite_real(self.cost, name="cost"))
        if self.cost < 0.0:
            raise ValueError("cost must be nonnegative")
        if self.executed is not None:
            object.__setattr__(self, "executed", _plain(self.executed, "executed"))

    @_equation("EQ-MEAS-OBS-005")
    def as_dict(self) -> dict[str, Any]:
        """Return the record as plain data with its kind and schema version.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        return {
            "kind": "DesignCandidate",
            "schema_version": RECORD_SCHEMA_VERSION,
            "candidate_id": self.candidate_id,
            "factors": dict(self.factors),
            "instrument_ids": list(self.instrument_ids),
            "calibration_ids": list(self.calibration_ids),
            "timing": list(self.timing),
            "independent_units": self.independent_units,
            "resources": dict(self.resources),
            "constraints": list(self.constraints),
            "cost": self.cost,
            "executed": None if self.executed is None else dict(self.executed),
        }

    @_equation("EQ-MEAS-OBS-005")
    def canonical_json(self) -> str:
        """Return the canonical JSON text.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        return canonical_json(self.as_dict())

    @_equation("EQ-MEAS-OBS-005")
    def digest(self) -> str:
        """Return the SHA-256 digest of the canonical JSON.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        return sha256_digest(self.canonical_json())

    @classmethod
    @_equation("EQ-MEAS-OBS-005")
    def from_json(cls, text: str) -> DesignCandidate:
        """Rebuild a candidate from canonical JSON.

        Args:
            text: JSON from :meth:`canonical_json`.

        Returns:
            The candidate.

        Raises:
            ValueError: If the kind or schema version is unknown, or a field
                is unknown or missing.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        doc = json.loads(text)
        _check_version(doc, "DesignCandidate")
        _check_fields(doc, "DesignCandidate")
        return cls(
            doc["candidate_id"],
            doc["factors"],
            tuple(doc["instrument_ids"]),
            tuple(doc["calibration_ids"]),
            tuple(doc["timing"]),
            doc["independent_units"],
            doc["resources"],
            tuple(doc["constraints"]),
            doc["cost"],
            doc["executed"],
        )


@dataclass(frozen=True)
class ResultEvidence:
    """What a result needs in order to be audited.

    Attributes:
        result_id: Identifier of the result.
        method: Name of the method that produced it.
        semantic_kind: What the number means (for example
            ``"expanded uncertainty"``, ``"posterior mean"``).
        assumptions: Assumptions the result relies on.
        valid_scope: The domain over which the result is claimed valid.
        status: ``"converged"``, ``"not-converged"``, ``"approximate"`` or
            ``"failed"``.
        diagnostics: Named diagnostic numbers or text.
        model_evaluations: Number of simulator or model calls.
        cost: Cost in the study's units, nonnegative.
        numerical_error: Declared bound or estimate of the numerical error,
            or ``None`` if none was assessed.
        data_ids: Identifiers of the data the result used.
        data_hash: Digest of those data, or empty text.
        seed_lineage: ``(path, seed)`` pairs of the random streams used.
        algorithm_version: Version of the algorithm or code.
        references: Source keys.
        warnings: Warnings raised while computing.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """

    result_id: str
    method: str
    semantic_kind: str
    assumptions: tuple[str, ...] = ()
    valid_scope: str = ""
    status: str = "converged"
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    model_evaluations: int = 0
    cost: float = 0.0
    numerical_error: float | None = None
    data_ids: tuple[str, ...] = ()
    data_hash: str = ""
    seed_lineage: tuple[tuple[str, int], ...] = ()
    algorithm_version: str = ""
    references: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    STATUSES = ("converged", "not-converged", "approximate", "failed")

    @_equation("EQ-MEAS-OBS-005")
    def __post_init__(self) -> None:
        """Validate and normalize every field.

        Raises:
            ValueError: If an identifier is empty, the status is unknown, a
                count or cost is negative, or a number is not finite.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        for name in ("result_id", "method", "semantic_kind"):
            _text(getattr(self, name), name)
        if self.status not in self.STATUSES:
            raise ValueError(f"status must be one of {self.STATUSES}")
        object.__setattr__(self, "assumptions", _texts(self.assumptions, "assumptions"))
        object.__setattr__(self, "diagnostics", _plain(self.diagnostics, "diagnostics"))
        if (
            isinstance(self.model_evaluations, bool)
            or not isinstance(self.model_evaluations, int)
            or self.model_evaluations < 0
        ):
            raise ValueError("model_evaluations must be a nonnegative integer")
        object.__setattr__(self, "cost", require_finite_real(self.cost, name="cost"))
        if self.cost < 0.0:
            raise ValueError("cost must be nonnegative")
        if self.numerical_error is not None:
            err = require_finite_real(self.numerical_error, name="numerical_error")
            if err < 0.0:
                raise ValueError("numerical_error must be nonnegative")
            object.__setattr__(self, "numerical_error", err)
        object.__setattr__(self, "data_ids", _texts(self.data_ids, "data_ids"))
        lineage = tuple((str(path), int(seed)) for path, seed in self.seed_lineage)
        object.__setattr__(self, "seed_lineage", lineage)
        object.__setattr__(self, "references", _texts(self.references, "references"))
        object.__setattr__(self, "warnings", _texts(self.warnings, "warnings"))

    @_equation("EQ-MEAS-OBS-005")
    def as_dict(self) -> dict[str, Any]:
        """Return the record as plain data with its kind and schema version.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        return {
            "kind": "ResultEvidence",
            "schema_version": RECORD_SCHEMA_VERSION,
            "result_id": self.result_id,
            "method": self.method,
            "semantic_kind": self.semantic_kind,
            "assumptions": list(self.assumptions),
            "valid_scope": self.valid_scope,
            "status": self.status,
            "diagnostics": dict(self.diagnostics),
            "model_evaluations": self.model_evaluations,
            "cost": self.cost,
            "numerical_error": self.numerical_error,
            "data_ids": list(self.data_ids),
            "data_hash": self.data_hash,
            "seed_lineage": [[path, seed] for path, seed in self.seed_lineage],
            "algorithm_version": self.algorithm_version,
            "references": list(self.references),
            "warnings": list(self.warnings),
        }

    @_equation("EQ-MEAS-OBS-005")
    def canonical_json(self) -> str:
        """Return the canonical JSON text.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        return canonical_json(self.as_dict())

    @_equation("EQ-MEAS-OBS-005")
    def digest(self) -> str:
        """Return the SHA-256 digest of the canonical JSON.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        return sha256_digest(self.canonical_json())

    @classmethod
    @_equation("EQ-MEAS-OBS-005")
    def from_json(cls, text: str) -> ResultEvidence:
        """Rebuild the evidence from canonical JSON.

        Args:
            text: JSON from :meth:`canonical_json`.

        Returns:
            The evidence record.

        Raises:
            ValueError: If the kind or schema version is unknown, or a field
                is unknown or missing.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        doc = json.loads(text)
        _check_version(doc, "ResultEvidence")
        _check_fields(doc, "ResultEvidence")
        return cls(
            doc["result_id"],
            doc["method"],
            doc["semantic_kind"],
            tuple(doc["assumptions"]),
            doc["valid_scope"],
            doc["status"],
            doc["diagnostics"],
            doc["model_evaluations"],
            doc["cost"],
            doc["numerical_error"],
            tuple(doc["data_ids"]),
            doc["data_hash"],
            tuple((p, s) for p, s in doc["seed_lineage"]),
            doc["algorithm_version"],
            tuple(doc["references"]),
            tuple(doc["warnings"]),
        )
