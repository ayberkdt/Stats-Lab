"""Measurement uncertainty sources with declared scope, and their graph.

A :class:`MeasurementSource` is one latent error with a standard
uncertainty, an evaluation type (A or B, which names how the uncertainty
was evaluated, not whether the effect is random or systematic) and a
:class:`SourceScope`. The scope decides what the source is shared across:
a source with scope ``OBSERVATION`` is a fresh latent variable for every
observation; any other scope is one latent variable per distinct key that
the observations declare for that scope (one per run, per session, per
reference, or one for the whole campaign).

A :class:`SourceGraph` lists observations with signed sensitivities to the
sources. For the linear model ``y = y0 + A s`` with latent instances ``s``
the covariance is ``Sigma_y = A Sigma_s A^T`` [EQ-MEAS-SRC-001], where
``Sigma_s`` is diagonal over latent instances. Sampling draws each latent
instance once per realization and pushes the same draw into every
observation that shares it, so the empirical covariance converges to the
closed form. Independence is never assumed between observations that
share a latent instance, and the graph never silently drops one.

References:
    [REF-JCGM-100-2008], [REF-JCGM-GUM-6-2020], [REF-JCGM-200-2012, entries 2.26, 2.28
    and 2.29].

"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import (
    RECORD_SCHEMA_VERSION,
    RandomStream,
    canonical_json,
    require_finite_real,
    resolve_stream,
    sha256_digest,
)

_RECORD_HEADER = frozenset({"kind", "schema_version"})
_SOURCE_FIELDS = frozenset(
    {
        "source_id",
        "standard_uncertainty",
        "evaluation",
        "scope",
        "law",
        "unit",
        "degrees_of_freedom",
        "description",
    }
)


class EvaluationType(StrEnum):
    """How a standard uncertainty was evaluated (VIM 2.28 and 2.29).

    References:
        [REF-JCGM-200-2012, entries 2.28 and 2.29], [REF-JCGM-100-2008]. No mathematical
        equation is evaluated.

    """

    TYPE_A = "A"
    TYPE_B = "B"


class SourceScope(StrEnum):
    """What one latent instance of a source is shared across.

    References:
        [REF-JCGM-GUM-6-2020], [REF-JCGM-100-2008]. No mathematical equation is
        evaluated.

    """

    OBSERVATION = "observation"
    CHANNEL = "channel"
    RUN = "run"
    SESSION = "session"
    REFERENCE = "reference"
    CAMPAIGN = "campaign"


class SourceLaw(StrEnum):
    """Probability law of a latent source, standardised by its uncertainty.

    ``NORMAL`` is Gaussian; ``RECTANGULAR`` is uniform with half-width
    ``sqrt(3) u``.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is
        evaluated.

    """

    NORMAL = "normal"
    RECTANGULAR = "rectangular"


@dataclass(frozen=True)
class MeasurementSource:
    """One declared source of measurement uncertainty.

    Args:
        source_id: Unique identifier; two observations that name the same
            ID and scope key share one latent variable.
        standard_uncertainty: Non-negative finite standard uncertainty in
            ``unit``.
        evaluation: Type A or Type B evaluation.
        scope: What one latent instance is shared across.
        law: Probability law used for sampling.
        unit: Unit symbol of the uncertainty (metadata only).
        degrees_of_freedom: Positive degrees of freedom, ``math.inf`` when
            the uncertainty is treated as exactly known.
        description: Free text.

    Raises:
        ValueError: If the identifier is empty, the uncertainty is negative
            or not finite, or the degrees of freedom are not positive.

    References:
        [REF-JCGM-100-2008],
        [REF-JCGM-200-2012, entry 2.26]. No mathematical equation is
        evaluated.

    """

    source_id: str
    standard_uncertainty: float
    evaluation: EvaluationType = EvaluationType.TYPE_B
    scope: SourceScope = SourceScope.CAMPAIGN
    law: SourceLaw = SourceLaw.NORMAL
    unit: str = ""
    degrees_of_freedom: float = math.inf
    description: str = ""

    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def __post_init__(self) -> None:
        """Validate and normalise the fields.

        Raises:
            ValueError: If a field is invalid.

        References:
            [REF-JCGM-100-2008]. No mathematical equation is
            evaluated.

        """
        if not isinstance(self.source_id, str) or not self.source_id.strip():
            raise ValueError("source_id must be non-empty text")
        u = require_finite_real(self.standard_uncertainty, name="standard_uncertainty")
        if u < 0.0:
            raise ValueError("standard_uncertainty must be non-negative")
        dof = float(self.degrees_of_freedom)
        if math.isnan(dof) or dof <= 0.0:
            raise ValueError("degrees_of_freedom must be positive")
        object.__setattr__(self, "standard_uncertainty", u)
        object.__setattr__(self, "degrees_of_freedom", dof)
        object.__setattr__(self, "evaluation", EvaluationType(self.evaluation))
        object.__setattr__(self, "scope", SourceScope(self.scope))
        object.__setattr__(self, "law", SourceLaw(self.law))

    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible description.

        Returns:
            Field names mapped to text or numbers; infinite degrees of
            freedom become ``None``.

        References:
            [REF-JCGM-100-2008]. No mathematical equation is
            evaluated.

        """
        return {
            "source_id": self.source_id,
            "standard_uncertainty": self.standard_uncertainty,
            "evaluation": self.evaluation.value,
            "scope": self.scope.value,
            "law": self.law.value,
            "unit": self.unit,
            "degrees_of_freedom": (
                None if math.isinf(self.degrees_of_freedom) else self.degrees_of_freedom
            ),
            "description": self.description,
        }

    @classmethod
    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def from_dict(cls, data: Mapping[str, object]) -> MeasurementSource:
        """Rebuild a source from :meth:`to_dict` output.

        Args:
            data: Mapping produced by :meth:`to_dict`.

        Returns:
            The source.

        References:
            [REF-JCGM-100-2008]. No mathematical equation is
            evaluated.

        """
        dof = data.get("degrees_of_freedom")
        return cls(
            source_id=str(data["source_id"]),
            standard_uncertainty=float(data["standard_uncertainty"]),  # type: ignore[arg-type]
            evaluation=EvaluationType(str(data["evaluation"])),
            scope=SourceScope(str(data["scope"])),
            law=SourceLaw(str(data["law"])),
            unit=str(data.get("unit", "")),
            degrees_of_freedom=math.inf if dof is None else float(dof),  # type: ignore[arg-type]
            description=str(data.get("description", "")),
        )

    @_equation("EQ-MEAS-OBS-005")
    @_equation("EQ-MEAS-SRC-002")
    def canonical_json(self) -> str:
        """Return the canonical JSON text of the versioned source record.

        The record is :meth:`to_dict` plus ``kind`` and ``schema_version``;
        keys are sorted and no whitespace is written, so equal sources give
        equal text.

        Returns:
            The canonical JSON text.

        References:
            [EQ-MEAS-SRC-002], [EQ-MEAS-OBS-005]. No mathematical equation is
            evaluated.

        """
        record: dict[str, object] = {
            "kind": "MeasurementSource",
            "schema_version": RECORD_SCHEMA_VERSION,
        }
        record.update(self.to_dict())
        return canonical_json(record)

    @_equation("EQ-MEAS-SRC-002")
    @_source(
        "REF-NIST-FIPS-180-4",
        where="Section 6.2",
        review="locator_checked",
        relation="background",
    )
    def digest(self) -> str:
        """Return ``"sha256:<hex>"`` of the canonical JSON text.

        Returns:
            The digest string.

        References:
            [EQ-MEAS-SRC-002], [REF-NIST-FIPS-180-4]. No mathematical equation
            is evaluated.

        """
        return sha256_digest(self.canonical_json())

    @classmethod
    @_equation("EQ-MEAS-SRC-002")
    def from_json(cls, text: str) -> MeasurementSource:
        """Rebuild a source from :meth:`canonical_json` text.

        Args:
            text: JSON text of a source record.

        Returns:
            The source.

        Raises:
            ValueError: If the kind, the schema version or the field set is
                not the one this version writes; no migration is defined.

        References:
            [EQ-MEAS-SRC-002]. No mathematical equation is evaluated.

        """
        document = json.loads(text)
        if not isinstance(document, dict) or document.get("kind") != (
            "MeasurementSource"
        ):
            raise ValueError("document is not a MeasurementSource record")
        version = document.get("schema_version")
        if version != RECORD_SCHEMA_VERSION:
            raise ValueError(
                f"unknown MeasurementSource schema version {version!r}; "
                "no migration is defined"
            )
        fields = {k: v for k, v in document.items() if k not in _RECORD_HEADER}
        if set(fields) - _SOURCE_FIELDS:
            raise ValueError(
                f"unknown record fields: {sorted(set(fields) - _SOURCE_FIELDS)}"
            )
        missing = {"source_id", "standard_uncertainty", "evaluation", "scope", "law"}
        if missing - set(fields):
            raise ValueError(f"missing record fields: {sorted(missing - set(fields))}")
        return cls.from_dict(fields)


@dataclass(frozen=True)
class SourceObservation:
    """One observation of a :class:`SourceGraph`.

    Args:
        observation_id: Unique identifier.
        sensitivities: Source ID mapped to the finite signed sensitivity of
            this observation to that source.
        scope_keys: Scope name mapped to the key this observation belongs
            to, for example ``{"run": "R3"}``. A scope that a referenced
            source needs and that is missing here is an error, except
            ``campaign`` (one key for everything) and ``observation``.

    Raises:
        ValueError: If the identifier is empty or a sensitivity is not
            finite.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is
        evaluated.

    """

    observation_id: str
    sensitivities: Mapping[str, float]
    scope_keys: Mapping[str, str] = field(default_factory=dict)

    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def __post_init__(self) -> None:
        """Validate the fields and freeze the mappings.

        Raises:
            ValueError: If a field is invalid.

        References:
            [REF-JCGM-100-2008]. No mathematical equation is
            evaluated.

        """
        if not isinstance(self.observation_id, str) or not self.observation_id.strip():
            raise ValueError("observation_id must be non-empty text")
        sens = {
            str(k): require_finite_real(v, name="sensitivity")
            for k, v in dict(self.sensitivities).items()
        }
        keys = {SourceScope(k).value: str(v) for k, v in dict(self.scope_keys).items()}
        object.__setattr__(self, "sensitivities", MappingProxyType(sens))
        object.__setattr__(self, "scope_keys", MappingProxyType(keys))


@dataclass(frozen=True)
class SourceGraph:
    """Observations linked to scoped measurement sources.

    Args:
        sources: Sources with unique identifiers.
        observations: Observations with unique identifiers; every source
            they reference must be declared.

    Raises:
        ValueError: If identifiers repeat, an observation references an
            undeclared source, or a needed scope key is missing.

    References:
        [EQ-MEAS-SRC-001], [REF-JCGM-100-2008],
        [REF-JCGM-GUM-6-2020].

    """

    sources: Sequence[MeasurementSource]
    observations: Sequence[SourceObservation]

    @_source("REF-JCGM-GUM-6-2020", where=None, relation="background")
    def __post_init__(self) -> None:
        """Validate identifiers, references and scope keys.

        Raises:
            ValueError: If the graph is inconsistent.

        References:
            [REF-JCGM-GUM-6-2020]. No mathematical equation is
            evaluated.

        """
        sources = tuple(self.sources)
        observations = tuple(self.observations)
        ids = [s.source_id for s in sources]
        if len(set(ids)) != len(ids):
            raise ValueError(
                "source IDs must be unique; a shared source is declared once"
            )
        oids = [o.observation_id for o in observations]
        if len(set(oids)) != len(oids):
            raise ValueError("observation IDs must be unique")
        by_id = {s.source_id: s for s in sources}
        for obs in observations:
            for sid in obs.sensitivities:
                if sid not in by_id:
                    raise ValueError(
                        f"{obs.observation_id} references undeclared source {sid}"
                    )
                scope = by_id[sid].scope
                if scope not in (SourceScope.OBSERVATION, SourceScope.CAMPAIGN) and (
                    scope.value not in obs.scope_keys
                ):
                    raise ValueError(
                        f"{obs.observation_id} needs a {scope.value!r} "
                        f"scope key for {sid}"
                    )
        object.__setattr__(self, "sources", sources)
        object.__setattr__(self, "observations", observations)

    @property
    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def observation_ids(self) -> tuple[str, ...]:
        """Return observation identifiers in graph order.

        References:
            [REF-JCGM-100-2008]. No mathematical equation is
            evaluated.

        """
        return tuple(o.observation_id for o in self.observations)

    @_source(
        "REF-JCGM-GUM-6-2020",
        where="Section 10.5.1",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (www.bipm.org).",
    )
    def _instance(self, obs: SourceObservation, source: MeasurementSource) -> str:
        """Return the key of the latent instance an observation draws from.

        Args:
            obs: Observation.
            source: Source it references.

        Returns:
            ``"<source_id>|<scope>|<key>"``.

        References:
            [REF-JCGM-GUM-6-2020, Section 10.5.1]. No mathematical equation is
            evaluated.

        """
        if source.scope is SourceScope.OBSERVATION:
            key = obs.observation_id
        elif source.scope is SourceScope.CAMPAIGN:
            key = obs.scope_keys.get("campaign", "*")
        else:
            key = obs.scope_keys[source.scope.value]
        return f"{source.source_id}|{source.scope.value}|{key}"

    @_source(
        "REF-JCGM-GUM-6-2020",
        where="Section 10.5.3",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (www.bipm.org).",
    )
    def latent_instances(self) -> tuple[str, ...]:
        """Return the distinct latent instances in first-use order.

        Returns:
            Instance keys ``"<source_id>|<scope>|<key>"``; their number is
            the number of independent draws per realization.

        References:
            [REF-JCGM-GUM-6-2020, Section 10.5.3]. No mathematical equation is
            evaluated.

        """
        by_id = {s.source_id: s for s in self.sources}
        seen: dict[str, None] = {}
        for obs in self.observations:
            for sid in obs.sensitivities:
                seen.setdefault(self._instance(obs, by_id[sid]), None)
        return tuple(seen)

    @_equation("EQ-MEAS-SRC-001")
    @_source(
        "REF-JCGM-100-2008",
        where="Section 5.2.2, Note 2; Annex H.2.3, Eq. (H.9)",
        review="equation_read",
        relation="background",
    )
    def design_matrix(self) -> tuple[tuple[str, ...], tuple[tuple[float, ...], ...]]:
        """Return latent instances and the sensitivity matrix ``A``.

        Returns:
            Instance keys and rows of ``A`` (observations by instances).

        References:
            [EQ-MEAS-SRC-001], [REF-JCGM-100-2008].

        """
        by_id = {s.source_id: s for s in self.sources}
        instances = self.latent_instances()
        column = {key: j for j, key in enumerate(instances)}
        rows = []
        for obs in self.observations:
            row = [0.0] * len(instances)
            for sid, c in obs.sensitivities.items():
                row[column[self._instance(obs, by_id[sid])]] += c
            rows.append(tuple(row))
        return instances, tuple(rows)

    @_equation("EQ-MEAS-SRC-001")
    @_source(
        "REF-JCGM-100-2008",
        where="Section 5.2.2, Note 2; Annex H.2.3, Eq. (H.9)",
        review="equation_read",
        relation="background",
    )
    @_scientific_method(
        "uncertis.source_graph.covariance",
        operation="uq.sources.observation_covariance",
    )
    def covariance(self) -> tuple[tuple[float, ...], ...]:
        """Return the observation covariance ``A Sigma_s A^T``.

        Returns:
            Symmetric matrix in observation order.

        References:
            [EQ-MEAS-SRC-001], [REF-JCGM-100-2008].

        """
        by_id = {s.source_id: s for s in self.sources}
        instances, a = self.design_matrix()
        var = [
            by_id[key.split("|", 1)[0]].standard_uncertainty ** 2 for key in instances
        ]
        n = len(a)
        return tuple(
            tuple(
                math.fsum(a[i][k] * var[k] * a[j][k] for k in range(len(var)))
                for j in range(n)
            )
            for i in range(n)
        )

    @_equation("EQ-MEAS-SRC-001")
    @_source(
        "REF-JCGM-100-2008",
        where="Section 5.2.2, Eq. (16)",
        review="equation_read",
        relation="background",
    )
    def combination_variance(
        self, weights: Mapping[str, float] | Sequence[float]
    ) -> float:
        """Return the variance of ``sum_i w_i y_i``, that is ``w^T Sigma w``.

        Args:
            weights: One finite weight per observation, as a sequence in
                graph order or a mapping keyed by observation ID (missing
                IDs weigh zero).

        Returns:
            The variance.

        Raises:
            ValueError: If a sequence has the wrong length or a key is
                unknown.

        References:
            [EQ-MEAS-SRC-001], [REF-JCGM-100-2008].

        """
        ids = self.observation_ids
        if isinstance(weights, Mapping):
            unknown = set(weights) - set(ids)
            if unknown:
                raise ValueError(f"unknown observation IDs: {sorted(unknown)}")
            w = [require_finite_real(weights.get(i, 0.0), name="weight") for i in ids]
        else:
            w = [require_finite_real(v, name="weight") for v in weights]
            if len(w) != len(ids):
                raise ValueError("one weight per observation is required")
        cov = self.covariance()
        return math.fsum(
            w[i] * cov[i][j] * w[j] for i in range(len(w)) for j in range(len(w))
        )

    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def subset(self, observation_ids: Sequence[str]) -> SourceGraph:
        """Return the graph restricted to some observations, in the given order.

        The covariance of the result equals the matching slice of the
        full covariance, because latent instances keep their keys.

        Args:
            observation_ids: Identifiers to keep, without repeats.

        Returns:
            The restricted graph with the sources those observations use.

        Raises:
            ValueError: If an identifier is unknown or repeated.

        References:
            [REF-JCGM-100-2008]. No mathematical equation is
            evaluated.

        """
        wanted = list(observation_ids)
        if len(set(wanted)) != len(wanted):
            raise ValueError("observation IDs must not repeat")
        by_obs = {o.observation_id: o for o in self.observations}
        missing = [i for i in wanted if i not in by_obs]
        if missing:
            raise ValueError(f"unknown observation IDs: {missing}")
        kept = [by_obs[i] for i in wanted]
        used = {sid for o in kept for sid in o.sensitivities}
        return SourceGraph([s for s in self.sources if s.source_id in used], kept)

    @_equation("EQ-MEAS-SRC-001")
    @_source(
        "REF-JCGM-101-2008",
        where="Section 7.3",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (www.bipm.org).",
    )
    def sample(
        self, realizations: int, seed: int | RandomStream
    ) -> list[tuple[float, ...]]:
        """Draw error vectors with each latent instance drawn once per realization.

        Args:
            realizations: Positive number of realizations.
            seed: Integer seed or :class:`~uncertis.core.RandomStream`.

        Returns:
            One tuple of observation errors per realization.

        Raises:
            ValueError: If ``realizations`` is not positive.

        References:
            [EQ-MEAS-SRC-001], [REF-JCGM-101-2008, Section 7.3].

        """
        if isinstance(realizations, bool) or not isinstance(realizations, int):
            raise TypeError("realizations must be an integer")
        if realizations < 1:
            raise ValueError("realizations must be positive")
        rng = resolve_stream(seed).child("measurement-sources").generator()
        by_id = {s.source_id: s for s in self.sources}
        instances, a = self.design_matrix()
        laws = [by_id[key.split("|", 1)[0]] for key in instances]
        root3 = math.sqrt(3.0)
        out = []
        for _ in range(realizations):
            draws = []
            for src in laws:
                u = src.standard_uncertainty
                if src.law is SourceLaw.NORMAL:
                    draws.append(rng.gauss(0.0, u))
                else:
                    draws.append(rng.uniform(-root3 * u, root3 * u))
            out.append(
                tuple(math.fsum(r[k] * draws[k] for k in range(len(draws))) for r in a)
            )
        return out

    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible description in canonical order.

        Returns:
            Sources and observations; observation order is kept because it
            defines the covariance ordering.

        References:
            [REF-JCGM-100-2008]. No mathematical equation is
            evaluated.

        """
        return {
            "sources": [s.to_dict() for s in self.sources],
            "observations": [
                {
                    "observation_id": o.observation_id,
                    "sensitivities": dict(sorted(o.sensitivities.items())),
                    "scope_keys": dict(sorted(o.scope_keys.items())),
                }
                for o in self.observations
            ],
        }

    @classmethod
    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def from_dict(cls, data: Mapping[str, object]) -> SourceGraph:
        """Rebuild a graph from :meth:`to_dict` output.

        Args:
            data: Mapping produced by :meth:`to_dict`.

        Returns:
            The graph.

        References:
            [REF-JCGM-100-2008]. No mathematical equation is
            evaluated.

        """
        sources = [MeasurementSource.from_dict(s) for s in data["sources"]]  # type: ignore[attr-defined]
        observations = [
            SourceObservation(o["observation_id"], o["sensitivities"], o["scope_keys"])
            for o in data["observations"]  # type: ignore[attr-defined]
        ]
        return cls(sources, observations)

    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def content_hash(self) -> str:
        """Return the SHA-256 of the canonical JSON description.

        Returns:
            Hexadecimal digest; equal graphs in equal order have equal
            hashes.

        References:
            [REF-JCGM-100-2008]. No mathematical equation is
            evaluated.

        """
        text = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return hashlib.sha256(text.encode("utf-8")).hexdigest()
