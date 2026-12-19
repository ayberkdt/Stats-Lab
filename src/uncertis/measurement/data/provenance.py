"""Experiment runs and a provenance graph with content digests.

:class:`ExperimentRun` records one physical run: its campaign, unit, planned
and actual conditions, the identifiers of its records and the digest of its
raw data. :class:`ProvenanceNode` and :class:`ProvenanceGraph` link ``data``,
``transformation`` and ``result`` nodes in a directed acyclic graph in the
vocabulary of W3C PROV (entity, activity). The digest of a node hashes its
own canonical content together with the digests of its parents, so changing
any input, configuration or upstream node changes the digest of every node
downstream of it [EQ-MEAS-QC-015]. Nodes store registered transformation
identifiers and plain configuration, never code; the graph is acyclic by
construction and ``from_json`` refuses an unknown schema version, a cycle
or an unknown parent.

Experimental (unreleased; ADR-0170).

References:
    [REF-W3C-PROV-2013], [REF-NIST-FIPS-180-4]. Equation [EQ-MEAS-QC-015].

"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis.core.evidence_records import canonical_json, sha256_digest

__all__ = [
    "PROVENANCE_SCHEMA_VERSION",
    "ExperimentRun",
    "ProvenanceGraph",
    "ProvenanceNode",
]

PROVENANCE_SCHEMA_VERSION = 1
"""Schema version of the canonical provenance JSON."""

NODE_KINDS = ("data", "transformation", "result")
"""Allowed node kinds: PROV entity, activity and a derived result."""


@dataclass(frozen=True)
class ExperimentRun:
    """One physical run of a campaign.

    Attributes:
        run_id: Identifier of the run, unique in its campaign.
        campaign_id: Identifier of the campaign.
        unit_id: Identifier of the independent experimental unit.
        planned: Planned conditions (plain JSON data).
        actual: Conditions that actually held; kept apart from ``planned``.
        record_ids: Identifiers of the records measured in this run.
        data_digest: Digest of the raw data of the run, or empty text.
        seed: Random seed of the run, if it used one.

    References:
        [EQ-MEAS-QC-015]. No mathematical equation is evaluated.

    """

    run_id: str
    campaign_id: str
    unit_id: str
    planned: Mapping[str, Any] = field(default_factory=dict)
    actual: Mapping[str, Any] = field(default_factory=dict)
    record_ids: tuple[str, ...] = ()
    data_digest: str = ""
    seed: int | None = None

    @_equation("EQ-MEAS-QC-015")
    def __post_init__(self) -> None:
        """Validate identifiers, record identifiers and conditions.

        Raises:
            ValueError: If an identifier is empty, a record identifier
                repeats, or a condition is not finite plain data.

        References:
            [EQ-MEAS-QC-015]. No mathematical equation is evaluated.

        """
        for name in ("run_id", "campaign_id", "unit_id"):
            if not getattr(self, name):
                raise ValueError(f"{name} must be nonempty")
        if len(set(self.record_ids)) != len(self.record_ids):
            raise ValueError("record_ids must be unique")
        object.__setattr__(self, "record_ids", tuple(self.record_ids))
        for name in ("planned", "actual"):
            value = dict(getattr(self, name))
            canonical_json(value)
            object.__setattr__(self, name, value)

    @_equation("EQ-MEAS-QC-015")
    def as_dict(self) -> dict[str, Any]:
        """Return the run as plain data.

        References:
            [EQ-MEAS-QC-015]. No mathematical equation is evaluated.

        """
        return {
            "run_id": self.run_id,
            "campaign_id": self.campaign_id,
            "unit_id": self.unit_id,
            "planned": dict(self.planned),
            "actual": dict(self.actual),
            "record_ids": list(self.record_ids),
            "data_digest": self.data_digest,
            "seed": self.seed,
        }

    @_equation("EQ-MEAS-QC-015")
    def digest(self) -> str:
        """Return the SHA-256 digest of the canonical run.

        References:
            [EQ-MEAS-QC-015]. No mathematical equation is evaluated.

        """
        return sha256_digest(canonical_json(self.as_dict()))

    @_equation("EQ-MEAS-QC-015")
    def as_node(self, node_id: str | None = None) -> ProvenanceNode:
        """Return the run as a root ``data`` node of a provenance graph.

        Args:
            node_id: Node identifier; defaults to ``"run:<run_id>"``.

        Returns:
            A data node whose payload digest is the digest of this run.

        References:
            [EQ-MEAS-QC-015]. No mathematical equation is evaluated.

        """
        return ProvenanceNode(
            node_id or f"run:{self.run_id}", "data", payload_digest=self.digest()
        )


@dataclass(frozen=True)
class ProvenanceNode:
    """One node of a provenance graph.

    Attributes:
        node_id: Unique identifier in the graph.
        kind: ``"data"``, ``"transformation"`` or ``"result"``.
        payload_digest: Digest of the content the node stands for (the raw
            data or the result); empty for a transformation.
        transform: Registered transformation identifier (transformations
            only); no code is stored or executed.
        config: Plain JSON configuration of a transformation.
        parents: Identifiers of the nodes this node derives from.

    References:
        [EQ-MEAS-QC-015]. No mathematical equation is evaluated.

    """

    node_id: str
    kind: str
    payload_digest: str = ""
    transform: str = ""
    config: Mapping[str, Any] = field(default_factory=dict)
    parents: tuple[str, ...] = ()

    @_equation("EQ-MEAS-QC-015")
    def __post_init__(self) -> None:
        """Validate the kind and its required fields.

        Raises:
            ValueError: If the kind is unknown, a data node has parents or
                no payload digest, a transformation lacks parents or an
                identifier, a result lacks parents, or a parent repeats.

        References:
            [EQ-MEAS-QC-015]. No mathematical equation is evaluated.

        """
        if not self.node_id:
            raise ValueError("node_id must be nonempty")
        if self.kind not in NODE_KINDS:
            raise ValueError(f"kind must be one of {NODE_KINDS}")
        if len(set(self.parents)) != len(self.parents):
            raise ValueError("parents must be distinct")
        if self.node_id in self.parents:
            raise ValueError("a node cannot be its own parent")
        if self.kind == "data" and (self.parents or not self.payload_digest):
            raise ValueError("a data node needs a payload digest and no parents")
        if self.kind == "transformation" and (not self.transform or not self.parents):
            raise ValueError("a transformation needs an identifier and parents")
        if self.kind == "result" and not self.parents:
            raise ValueError("a result needs parents")
        config = dict(self.config)
        canonical_json(config)
        object.__setattr__(self, "config", config)
        object.__setattr__(self, "parents", tuple(self.parents))

    @_equation("EQ-MEAS-QC-015")
    def as_dict(self) -> dict[str, Any]:
        """Return the node as plain data.

        References:
            [EQ-MEAS-QC-015]. No mathematical equation is evaluated.

        """
        return {
            "node_id": self.node_id,
            "kind": self.kind,
            "payload_digest": self.payload_digest,
            "transform": self.transform,
            "config": dict(self.config),
            "parents": sorted(self.parents),
        }


@dataclass(frozen=True)
class ProvenanceGraph:
    """Acyclic graph of provenance nodes, extended by :meth:`add`.

    Attributes:
        nodes: Nodes in insertion order; every parent precedes its children.

    References:
        [EQ-MEAS-QC-015]. No mathematical equation is evaluated.

    """

    nodes: tuple[ProvenanceNode, ...] = ()

    @_equation("EQ-MEAS-QC-015")
    def add(self, node: ProvenanceNode) -> ProvenanceGraph:
        """Return a new graph with ``node`` appended.

        Args:
            node: The node; its parents must already be present.

        Returns:
            The extended graph; the original is unchanged.

        Raises:
            ValueError: If the identifier repeats or a parent is unknown.

        References:
            [EQ-MEAS-QC-015]. No mathematical equation is evaluated.

        """
        known = {n.node_id for n in self.nodes}
        if node.node_id in known:
            raise ValueError(f"duplicate node id {node.node_id!r}")
        missing = [p for p in node.parents if p not in known]
        if missing:
            raise ValueError(f"unknown parent node(s): {missing}")
        return ProvenanceGraph((*self.nodes, node))

    @_equation("EQ-MEAS-QC-015")
    def digests(self) -> dict[str, str]:
        """Return the digest of every node.

        The digest of a node is the SHA-256 of the canonical JSON of its
        fields in which each parent identifier is accompanied by the digest
        of that parent, in sorted parent order [EQ-MEAS-QC-015].

        Returns:
            Mapping from node identifier to ``"sha256:<hex>"``.

        References:
            [EQ-MEAS-QC-015]. No mathematical equation is evaluated.

        """
        result: dict[str, str] = {}
        for node in self.nodes:
            body = node.as_dict()
            body["parents"] = [[p, result[p]] for p in sorted(node.parents)]
            result[node.node_id] = sha256_digest(canonical_json(body))
        return result

    @_equation("EQ-MEAS-QC-015")
    def descendants(self, node_id: str) -> tuple[str, ...]:
        """Return the identifiers downstream of a node, in insertion order.

        Args:
            node_id: A node of the graph.

        Returns:
            Every node that has ``node_id`` among its ancestors.

        Raises:
            ValueError: If the node is unknown.

        References:
            [EQ-MEAS-QC-015]. No mathematical equation is evaluated.

        """
        if node_id not in {n.node_id for n in self.nodes}:
            raise ValueError(f"unknown node {node_id!r}")
        reached = {node_id}
        out: list[str] = []
        for node in self.nodes:
            if node.node_id not in reached and reached.intersection(node.parents):
                reached.add(node.node_id)
                out.append(node.node_id)
        return tuple(out)

    @_equation("EQ-MEAS-QC-015")
    def canonical_json(self) -> str:
        """Return the deterministic JSON with the schema version and digests.

        References:
            [EQ-MEAS-QC-015]. No mathematical equation is evaluated.

        """
        digests = self.digests()
        doc = {
            "schema_version": PROVENANCE_SCHEMA_VERSION,
            "nodes": sorted(
                ({**n.as_dict(), "digest": digests[n.node_id]} for n in self.nodes),
                key=lambda d: d["node_id"],
            ),
        }
        return canonical_json(doc)

    @_equation("EQ-MEAS-QC-015")
    def digest(self) -> str:
        """Return the SHA-256 digest of the canonical JSON.

        References:
            [EQ-MEAS-QC-015]. No mathematical equation is evaluated.

        """
        return sha256_digest(self.canonical_json())

    @classmethod
    @_equation("EQ-MEAS-QC-015")
    def from_json(cls, text: str) -> ProvenanceGraph:
        """Rebuild a graph from canonical JSON, checking it.

        Args:
            text: JSON from :meth:`canonical_json`.

        Returns:
            The graph with parents before children.

        Raises:
            ValueError: If the schema version is unknown, the graph has a
                cycle or an unknown parent, or a stored digest does not match
                the recomputed one.

        References:
            [EQ-MEAS-QC-015]. No mathematical equation is evaluated.

        """
        doc = json.loads(text)
        version = doc.get("schema_version")
        if version != PROVENANCE_SCHEMA_VERSION:
            raise ValueError(
                f"unknown provenance schema version {version!r}; "
                "no migration is defined"
            )
        pending = {
            d["node_id"]: ProvenanceNode(
                d["node_id"],
                d["kind"],
                d["payload_digest"],
                d["transform"],
                d["config"],
                tuple(d["parents"]),
            )
            for d in doc["nodes"]
        }
        graph = cls()
        while pending:
            present = {n.node_id for n in graph.nodes}
            ready = sorted(
                nid for nid, n in pending.items() if present.issuperset(n.parents)
            )
            if not ready:
                raise ValueError(
                    "the graph has a cycle or an unknown parent among "
                    f"{sorted(pending)}"
                )
            for nid in ready:
                graph = graph.add(pending.pop(nid))
        stored = {d["node_id"]: d.get("digest") for d in doc["nodes"]}
        for nid, digest in graph.digests().items():
            if stored[nid] != digest:
                raise ValueError(f"digest of node {nid!r} does not match its content")
        return graph
