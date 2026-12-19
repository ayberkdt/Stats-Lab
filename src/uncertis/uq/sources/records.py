"""Serialisable, hashed records of a :class:`~uncertis.uq.SourceGraph`.

:meth:`SourceGraph.to_dict` and :meth:`SourceGraph.content_hash` give a
description and one digest. This module adds the versioned record that a
workflow stores and reads back [EQ-MEAS-SRC-014]:

- every node (a source or an observation) has its own SHA-256 digest of
  its canonical JSON text, so a change can be located;
- the graph digest is the digest of the canonical text of the ordered node
  digests, so a change of any node, of the node order or of the schema
  version changes it;
- :meth:`SourceGraphRecord.from_dict` and :meth:`SourceGraphRecord.from_json`
  refuse another kind, an unknown schema version, an unknown or missing
  field and any digest that does not match the content, instead of
  migrating or trusting the stored digest;
- the round trip ``graph -> record -> text -> record -> graph`` is exact:
  floats are written with the shortest text that parses back to the same
  value, and an infinite number of degrees of freedom is written as null.

Observation order is part of the record because it defines the order of the
rows of the covariance matrix.

Layer: ``uq`` (2).

References:
    [REF-JCGM-100-2008], [REF-NIST-FIPS-180-4], [EQ-MEAS-OBS-005].

"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis.core import (
    RECORD_SCHEMA_VERSION,
    canonical_json,
    sha256_digest,
)
from uncertis.uq.sources.graph import MeasurementSource, SourceGraph, SourceObservation

__all__ = ["SourceGraphRecord"]

_KIND = "SourceGraphRecord"
_FIELDS = frozenset(
    {
        "kind",
        "schema_version",
        "sources",
        "observations",
        "node_digests",
        "graph_digest",
    }
)


@_equation("EQ-MEAS-SRC-014")
def _observation_dict(obs: SourceObservation) -> dict[str, object]:
    """Return the plain description of one observation node.

    Args:
        obs: The observation.

    Returns:
        Identifier, sensitivities and scope keys with sorted keys.

    References:
        [EQ-MEAS-SRC-014]. No mathematical equation is evaluated.

    """
    return {
        "observation_id": obs.observation_id,
        "sensitivities": dict(sorted(obs.sensitivities.items())),
        "scope_keys": dict(sorted(obs.scope_keys.items())),
    }


@_equation("EQ-MEAS-OBS-005")
@_equation("EQ-MEAS-SRC-014")
def _node_digest(node_kind: str, body: Mapping[str, object]) -> str:
    """Return the digest of one node.

    Args:
        node_kind: ``"source"`` or ``"observation"``.
        body: The plain description of the node.

    Returns:
        ``"sha256:<hex>"`` of the canonical JSON of the tagged node.

    References:
        [EQ-MEAS-SRC-014], [EQ-MEAS-OBS-005]. No mathematical equation is
        evaluated.

    """
    return sha256_digest(canonical_json({"node": node_kind, "body": dict(body)}))


@_equation("EQ-MEAS-OBS-005")
@_equation("EQ-MEAS-SRC-014")
def _graph_digest(node_digests: Mapping[str, str], order: list[str]) -> str:
    """Return the digest of the ordered node digests.

    Args:
        node_digests: Node key mapped to its digest.
        order: Node keys in record order (sources, then observations).

    Returns:
        ``"sha256:<hex>"`` of the canonical JSON of the versioned list.

    References:
        [EQ-MEAS-SRC-014], [EQ-MEAS-OBS-005]. No mathematical equation is
        evaluated.

    """
    return sha256_digest(
        canonical_json(
            {
                "kind": _KIND,
                "schema_version": RECORD_SCHEMA_VERSION,
                "nodes": [[key, node_digests[key]] for key in order],
            }
        )
    )


@dataclass(frozen=True)
class SourceGraphRecord:
    """The versioned, hashed record of a :class:`~uncertis.uq.SourceGraph`.

    Build it with :meth:`from_graph`; read it back with :meth:`from_dict` or
    :meth:`from_json`; rebuild the graph with :meth:`to_graph`.

    Attributes:
        sources: Plain descriptions of the sources, in graph order.
        observations: Plain descriptions of the observations, in graph order.
        node_digests: ``"source:<id>"`` or ``"observation:<id>"`` mapped to
            the node digest.
        graph_digest: Digest of the ordered node digests.

    References:
        [EQ-MEAS-SRC-014]. No mathematical equation is evaluated.

    """

    sources: tuple[Mapping[str, object], ...]
    observations: tuple[Mapping[str, object], ...]
    node_digests: Mapping[str, str]
    graph_digest: str

    @classmethod
    @_equation("EQ-MEAS-SRC-014")
    def from_graph(cls, graph: SourceGraph) -> SourceGraphRecord:
        """Build the record of a graph.

        Args:
            graph: The source graph.

        Returns:
            The record with all digests computed.

        References:
            [EQ-MEAS-SRC-014]. No mathematical equation is evaluated.

        """
        sources = tuple(s.to_dict() for s in graph.sources)
        observations = tuple(_observation_dict(o) for o in graph.observations)
        return cls._with_digests(sources, observations)

    @classmethod
    @_equation("EQ-MEAS-SRC-014")
    def _with_digests(
        cls,
        sources: tuple[Mapping[str, object], ...],
        observations: tuple[Mapping[str, object], ...],
    ) -> SourceGraphRecord:
        """Compute the digests of the given node descriptions.

        Args:
            sources: Source descriptions.
            observations: Observation descriptions.

        Returns:
            The record.

        References:
            [EQ-MEAS-SRC-014]. No mathematical equation is evaluated.

        """
        digests: dict[str, str] = {}
        order: list[str] = []
        for body in sources:
            key = f"source:{body['source_id']}"
            digests[key] = _node_digest("source", body)
            order.append(key)
        for body in observations:
            key = f"observation:{body['observation_id']}"
            digests[key] = _node_digest("observation", body)
            order.append(key)
        return cls(sources, observations, digests, _graph_digest(digests, order))

    @_equation("EQ-MEAS-SRC-014")
    def to_graph(self) -> SourceGraph:
        """Rebuild the graph.

        Returns:
            A :class:`~uncertis.uq.SourceGraph` equal in content to the one
            the record was built from.

        References:
            [EQ-MEAS-SRC-014]. No mathematical equation is evaluated.

        """
        return SourceGraph(
            [MeasurementSource.from_dict(s) for s in self.sources],
            [
                SourceObservation(
                    str(o["observation_id"]),
                    o["sensitivities"],  # type: ignore[arg-type]
                    o["scope_keys"],  # type: ignore[arg-type]
                )
                for o in self.observations
            ],
        )

    @_equation("EQ-MEAS-SRC-014")
    def to_dict(self) -> dict[str, object]:
        """Return the JSON-compatible record with its header.

        Returns:
            Kind, schema version, nodes and digests.

        References:
            [EQ-MEAS-SRC-014]. No mathematical equation is evaluated.

        """
        return {
            "kind": _KIND,
            "schema_version": RECORD_SCHEMA_VERSION,
            "sources": [dict(s) for s in self.sources],
            "observations": [dict(o) for o in self.observations],
            "node_digests": dict(sorted(self.node_digests.items())),
            "graph_digest": self.graph_digest,
        }

    @_equation("EQ-MEAS-OBS-005")
    @_equation("EQ-MEAS-SRC-014")
    def canonical_json(self) -> str:
        """Return the canonical JSON text of the record.

        Returns:
            Text with sorted keys and no whitespace.

        References:
            [EQ-MEAS-SRC-014], [EQ-MEAS-OBS-005]. No mathematical equation is
            evaluated.

        """
        return canonical_json(self.to_dict())

    @classmethod
    @_equation("EQ-MEAS-SRC-014")
    def from_dict(cls, data: Mapping[str, object]) -> SourceGraphRecord:
        """Read a record and verify every digest against the content.

        Args:
            data: Mapping as produced by :meth:`to_dict`.

        Returns:
            The record.

        Raises:
            ValueError: If the kind or the schema version is not the one
                this version writes, a field is unknown or missing, the
                content does not form a valid graph, or a stored digest
                differs from the digest recomputed from the content.

        References:
            [EQ-MEAS-SRC-014]. No mathematical equation is evaluated.

        """
        if data.get("kind") != _KIND:
            raise ValueError("document is not a SourceGraphRecord")
        version = data.get("schema_version")
        if version != RECORD_SCHEMA_VERSION:
            raise ValueError(
                f"unknown SourceGraphRecord schema version {version!r}; "
                "no migration is defined"
            )
        extra = set(data) - _FIELDS
        if extra:
            raise ValueError(f"unknown record fields: {sorted(extra)}")
        missing = _FIELDS - set(data)
        if missing:
            raise ValueError(f"missing record fields: {sorted(missing)}")
        sources = tuple(dict(s) for s in data["sources"])  # type: ignore[attr-defined]
        observations = tuple(
            dict(o)
            for o in data["observations"]  # type: ignore[attr-defined]
        )
        record = cls._with_digests(sources, observations)
        stored = dict(data["node_digests"])  # type: ignore[call-overload]
        if stored != dict(record.node_digests):
            bad = sorted(
                key
                for key in set(stored) | set(record.node_digests)
                if stored.get(key) != record.node_digests.get(key)
            )
            raise ValueError(f"node digests do not match the content: {bad}")
        if data["graph_digest"] != record.graph_digest:
            raise ValueError("graph digest does not match the content")
        record.to_graph()
        return record

    @classmethod
    @_equation("EQ-MEAS-SRC-014")
    def from_json(cls, text: str) -> SourceGraphRecord:
        """Read a record from :meth:`canonical_json` text.

        Args:
            text: JSON text.

        Returns:
            The record.

        Raises:
            ValueError: As :meth:`from_dict`, and if the text is not a JSON
                object.

        References:
            [EQ-MEAS-SRC-014]. No mathematical equation is evaluated.

        """
        document = json.loads(text)
        if not isinstance(document, dict):
            raise ValueError("document is not a SourceGraphRecord")
        return cls.from_dict(document)
