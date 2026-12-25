"""Calibration chains, certificate records and recalibration risk.

Metrological traceability is a property of a measurement result that rests
on a documented, unbroken chain of calibrations, each with its stated
uncertainty (VIM 2.41). Software can record the chain and check its
metadata; it cannot confer traceability. :class:`TraceabilityGraph` therefore
reports one of three states, ``chain incomplete``, ``metadata verified`` and
``external evidence required``, and never a confirmed physical traceability.

The chain is a tree of :class:`TraceabilityNode` records (each traced to at
most one parent), so two instruments calibrated against one laboratory
reference share every upstream node. The graph is exported as a
:class:`~uncertis.uq.SourceGraph` in which each node is one campaign-scoped
source: a shared standard then appears once, correlates the instruments it
calibrated and cancels in their difference [EQ-MEAS-TRC-001].

A calibration interval is a policy, not an expiry date. The linear drift
model of :class:`LinearDriftModel` gives the probability that an instrument
is out of tolerance after a time ``t`` [EQ-MEAS-TRC-002], and
:func:`recalibration_interval` returns the longest candidate interval whose
risk stays under a limit and never beyond the mandated maximum
[EQ-MEAS-TRC-003]; the recommendation is always for a person to review.

Assumptions:
    Each node has one parent; a calibration against several references is
    not modelled. Certificate dates are calendar dates; time zones are not
    handled. Drift is linear in time with a normally distributed rate and
    initial bias.

Common pitfalls:
    - A missing upstream link is a flagged condition, and
      :meth:`TraceabilityGraph.source_graph` refuses it instead of dropping
      the upstream uncertainty.
    - Treating two instruments traced to one reference as independent
      overstates the uncertainty of their difference and understates that
      of their mean.
    - The out-of-tolerance probability is conditional on the drift model;
      sparse or censored inspection history is not modelled here.

References:
    [REF-JCGM-200-2012, entries 2.39 and 2.41], [REF-ILAC-G24-2022],
    [REF-EHRLICH-RASBERRY-1998], [REF-HACKEL-2021-DCC],
    [REF-ISO-IEC-17025-2017], [REF-JCGM-100-2008], [EQ-MEAS-SRC-001].

"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core._checks import finite_real, known_number
from uncertis.measurement.traceability._shared import (
    two_sided_exceedance as _normal_two_sided_exceedance,
)
from uncertis.uq.sources.graph import (
    EvaluationType,
    MeasurementSource,
    SourceGraph,
    SourceObservation,
    SourceScope,
)

# ------------------------------------------------------------- records


class TraceabilityState(StrEnum):
    """Outcome of a metadata check of a calibration chain.

    None of the states asserts physical traceability.

    References:
        [REF-JCGM-200-2012, entry 2.41]. No mathematical equation is
        evaluated.

    """

    CHAIN_INCOMPLETE = "chain incomplete"
    METADATA_VERIFIED = "metadata verified"
    EXTERNAL_EVIDENCE_REQUIRED = "external evidence required"


class CertificateStatus(StrEnum):
    """Status of a calibration certificate.

    References:
        [REF-ISO-IEC-17025-2017]. No mathematical equation is evaluated.

    """

    ISSUED = "issued"
    SUPERSEDED = "superseded"
    WITHDRAWN = "withdrawn"


@dataclass(frozen=True)
class TraceabilityNode:
    """One standard or instrument in a calibration chain.

    Args:
        node_id: Unique identifier.
        standard_uncertainty: Standard uncertainty, in ``unit``, that this
            node's calibration against its parent adds (for a root, the
            uncertainty of the standard itself).
        unit: Unit symbol; a node and its parent must use the same one.
        traced_to: Identifier of the parent node, or ``None`` for a root
            (a primary or national standard whose evidence is external).
        description: Free text.

    Raises:
        ValueError: If the identifier is empty, the uncertainty is negative
            or not finite, or the node is traced to itself.

    References:
        [REF-JCGM-200-2012, entry 2.41], [REF-JCGM-100-2008]. No
        mathematical equation is evaluated.

    """

    node_id: str
    standard_uncertainty: float
    unit: str
    traced_to: str | None = None
    description: str = ""

    @_source(
        "REF-JCGM-200-2012",
        where="entry 2.41",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (www.bipm.org).",
    )
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If a field is invalid.

        References:
            [REF-JCGM-200-2012, entry 2.41]. No mathematical equation is
            evaluated.

        """
        if not isinstance(self.node_id, str) or not self.node_id.strip():
            raise ValueError("node_id must be non-empty text")
        u = require_finite_real(self.standard_uncertainty, name="uncertainty")
        if u < 0.0:
            raise ValueError("standard_uncertainty must be non-negative")
        if self.traced_to == self.node_id:
            raise ValueError(f"{self.node_id} cannot be traced to itself")


@dataclass(frozen=True)
class CalibrationCertificate:
    """Metadata of one calibration certificate (not its signature).

    Args:
        certificate_id: Unique identifier.
        instrument_id: The calibrated node.
        reference_id: The node it was calibrated against.
        issuer: Issuing laboratory (text; not verified).
        issued: Date of issue.
        valid_from: First date on which the certificate applies.
        valid_until: Last date on which it applies by the laboratory's
            policy, or ``None`` when no limit is stated (an interval is not
            an expiry date).
        quantity: Measured quantity (text).
        unit: Unit symbol.
        range_low: Lower end of the calibrated range.
        range_high: Upper end of the calibrated range.
        standard_uncertainty: Standard uncertainty stated on the
            certificate.
        coverage_factor: Coverage factor of the stated expanded
            uncertainty; required, never assumed to be 2.
        status: Certificate status.
        digest: Digest of the raw certificate; empty when unknown.
        as_found: Deviation found before adjustment, if recorded.
        as_left: Deviation left after adjustment, if recorded.

    Raises:
        ValueError: If an identifier is empty, a date or range is
            inconsistent, or an uncertainty or coverage factor is invalid.

    References:
        [REF-ISO-IEC-17025-2017], [REF-HACKEL-2021-DCC],
        [REF-EHRLICH-RASBERRY-1998]. No mathematical equation is
        evaluated.

    """

    certificate_id: str
    instrument_id: str
    reference_id: str
    issuer: str
    issued: date
    valid_from: date
    valid_until: date | None
    quantity: str
    unit: str
    range_low: float
    range_high: float
    standard_uncertainty: float
    coverage_factor: float
    status: CertificateStatus = CertificateStatus.ISSUED
    digest: str = ""
    as_found: float | None = None
    as_left: float | None = None

    @_source("REF-ISO-IEC-17025-2017", where=None, relation="background")
    def __post_init__(self) -> None:
        """Validate identifiers, dates, range and uncertainty.

        Raises:
            ValueError: If a field is invalid.

        References:
            [REF-ISO-IEC-17025-2017]. No mathematical equation is
            evaluated.

        """
        for name in ("certificate_id", "instrument_id", "reference_id", "issuer"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty text")
        if self.instrument_id == self.reference_id:
            raise ValueError("an instrument cannot be calibrated against itself")
        if not isinstance(self.issued, date) or not isinstance(self.valid_from, date):
            raise ValueError("issued and valid_from must be dates")
        if self.valid_from < self.issued:
            raise ValueError("valid_from cannot precede the date of issue")
        if self.valid_until is not None and self.valid_until < self.valid_from:
            raise ValueError("valid_until cannot precede valid_from")
        lo = require_finite_real(self.range_low, name="range_low")
        hi = require_finite_real(self.range_high, name="range_high")
        if lo > hi:
            raise ValueError("range_low must not exceed range_high")
        if require_finite_real(self.standard_uncertainty, name="u") < 0.0:
            raise ValueError("standard_uncertainty must be non-negative")
        if require_finite_real(self.coverage_factor, name="k") < 1.0:
            raise ValueError("coverage_factor must be at least 1")
        object.__setattr__(self, "status", CertificateStatus(self.status))

    @property
    @_source(
        "REF-JCGM-100-2008",
        where="Section 6.2.1, Eq. (18)",
        review="equation_read",
        relation="background",
    )
    def expanded_uncertainty(self) -> float:
        """Return ``k u``, the expanded uncertainty with the stated factor.

        References:
            [REF-JCGM-100-2008]. No mathematical equation is evaluated
            beyond the product of coverage factor and standard uncertainty.

        """
        return self.coverage_factor * self.standard_uncertainty

    @_source("REF-EHRLICH-RASBERRY-1998", where=None, relation="background")
    @_source("REF-ISO-IEC-17025-2017", where=None, relation="background")
    def applies(self, when: date, value: float | None = None) -> bool:
        """Return whether the certificate applies on a date and at a value.

        Args:
            when: Measurement date.
            value: Measured value to test against the calibrated range, or
                ``None`` to skip the range test.

        Returns:
            ``True`` when the status is not withdrawn, ``when`` lies in the
            validity window and the value (if given) lies in the range.

        Raises:
            ValueError: If a number is missing.

        References:
            [REF-ISO-IEC-17025-2017], [REF-EHRLICH-RASBERRY-1998]. No
            mathematical equation is evaluated.

        """
        if value is not None:
            known_number(value, "value")
        if self.status is CertificateStatus.WITHDRAWN:
            return False
        if when < self.valid_from:
            return False
        if self.valid_until is not None and when > self.valid_until:
            return False
        if value is not None and not self.range_low <= value <= self.range_high:
            return False
        return True


@dataclass(frozen=True)
class ValidityAssessment:
    """Result of a metadata check of one instrument's chain.

    Attributes:
        instrument_id: The instrument assessed.
        when: Measurement date.
        state: One of the three :class:`TraceabilityState` values.
        path: Node IDs from the instrument towards the root (it stops at a
            missing link).
        certificates: Certificate IDs selected for each calibrated node, in
            path order.
        problems: What makes the chain incomplete or the evidence open.
        notes: Standing caveats (software cannot confirm physical
            traceability).

    References:
        [REF-JCGM-200-2012, entry 2.41], [REF-ISO-IEC-17025-2017]. No
        mathematical equation is evaluated.

    """

    instrument_id: str
    when: date
    state: TraceabilityState
    path: tuple[str, ...]
    certificates: tuple[str, ...]
    problems: tuple[str, ...]
    notes: tuple[str, ...] = field(default_factory=tuple)


_STANDING_NOTE = (
    "metadata only: the root standard, the certificates themselves and the "
    "physical chain need external evidence; no traceability is confirmed"
)


@dataclass(frozen=True)
class TraceabilityGraph:
    """Calibration chain with its certificate history.

    Args:
        nodes: Nodes with unique identifiers.
        certificates: Certificates with unique identifiers, several per
            instrument allowed; their instrument and reference must be
            nodes and the reference must be the node's parent.

    Raises:
        ValueError: On duplicate identifiers, a cycle, a unit that differs
            between a node and its parent, or a certificate whose
            instrument, reference or unit contradicts the nodes.

    References:
        [EQ-MEAS-TRC-001], [REF-JCGM-200-2012, entry 2.41],
        [REF-HACKEL-2021-DCC].

    """

    nodes: Sequence[TraceabilityNode]
    certificates: Sequence[CalibrationCertificate] = ()

    @_source(
        "REF-JCGM-200-2012",
        where="entry 2.41",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (www.bipm.org).",
    )
    def __post_init__(self) -> None:
        """Validate identifiers, cycles, units and certificate links.

        Raises:
            ValueError: If the graph is inconsistent.

        References:
            [REF-JCGM-200-2012, entry 2.41]. No mathematical equation is
            evaluated.

        """
        nodes = tuple(self.nodes)
        certs = tuple(self.certificates)
        by_id = {n.node_id: n for n in nodes}
        if len(by_id) != len(nodes):
            raise ValueError("node IDs must be unique")
        if len({c.certificate_id for c in certs}) != len(certs):
            raise ValueError("certificate IDs must be unique")
        for node in nodes:
            seen = {node.node_id}
            cur = node
            while cur.traced_to is not None and cur.traced_to in by_id:
                cur = by_id[cur.traced_to]
                if cur.node_id in seen:
                    raise ValueError(f"cycle in the chain at {cur.node_id}")
                seen.add(cur.node_id)
            if node.traced_to in by_id and by_id[node.traced_to].unit != node.unit:
                raise ValueError(
                    f"unit of {node.node_id} ({node.unit}) differs from its "
                    f"parent {node.traced_to}"
                )
        for cert in certs:
            if cert.instrument_id not in by_id:
                raise ValueError(f"{cert.certificate_id}: unknown instrument")
            node = by_id[cert.instrument_id]
            if node.traced_to != cert.reference_id:
                raise ValueError(
                    f"{cert.certificate_id}: reference {cert.reference_id} is "
                    f"not the parent of {cert.instrument_id}"
                )
            if cert.unit != node.unit:
                raise ValueError(f"{cert.certificate_id}: unit differs from node")
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "certificates", certs)

    @_source(
        "REF-JCGM-200-2012",
        where="entry 2.41",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (www.bipm.org).",
    )
    def _node(self, node_id: str) -> TraceabilityNode:
        """Return a node by identifier.

        Args:
            node_id: Identifier.

        Returns:
            The node.

        Raises:
            ValueError: If the identifier is unknown.

        References:
            [REF-JCGM-200-2012, entry 2.41]. No mathematical equation is
            evaluated.

        """
        for node in self.nodes:
            if node.node_id == node_id:
                return node
        raise ValueError(f"unknown node {node_id}")

    @_source(
        "REF-JCGM-200-2012",
        where="entry 2.41",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (www.bipm.org).",
    )
    def missing_links(self) -> tuple[tuple[str, str], ...]:
        """Return ``(child, parent)`` pairs whose parent is not a node.

        References:
            [REF-JCGM-200-2012, entry 2.41]. No mathematical equation is
            evaluated.

        """
        ids = {n.node_id for n in self.nodes}
        return tuple(
            (n.node_id, n.traced_to)
            for n in self.nodes
            if n.traced_to is not None and n.traced_to not in ids
        )

    @_equation("EQ-MEAS-TRC-001")
    def path(self, node_id: str) -> tuple[str, ...]:
        """Return node IDs from ``node_id`` towards the root.

        Args:
            node_id: Starting node.

        Returns:
            The IDs, stopping at a missing link (the missing parent is not
            listed).

        References:
            [EQ-MEAS-TRC-001]. No mathematical equation is evaluated.

        """
        ids = {n.node_id for n in self.nodes}
        out = []
        cur = self._node(node_id)
        while True:
            out.append(cur.node_id)
            if cur.traced_to is None or cur.traced_to not in ids:
                return tuple(out)
            cur = self._node(cur.traced_to)

    @_source("REF-EHRLICH-RASBERRY-1998", where=None, relation="background")
    @_source("REF-ISO-IEC-17025-2017", where=None, relation="background")
    def select_certificate(
        self, instrument_id: str, when: date, value: float | None = None
    ) -> CalibrationCertificate | None:
        """Return the certificate that applies on a date and at a value.

        Earlier certificates stay in the history; among those that apply,
        the most recently issued is selected.

        Args:
            instrument_id: Calibrated node.
            when: Measurement date.
            value: Optional measured value for the range test.

        Returns:
            The certificate, or ``None`` when none applies.

        Raises:
            ValueError: If a number is missing.

        References:
            [REF-EHRLICH-RASBERRY-1998], [REF-ISO-IEC-17025-2017]. No
            mathematical equation is evaluated.

        """
        if value is not None:
            known_number(value, "value")
        self._node(instrument_id)
        found = [
            c
            for c in self.certificates
            if c.instrument_id == instrument_id and c.applies(when, value)
        ]
        if not found:
            return None
        return max(found, key=lambda c: (c.issued, c.certificate_id))

    @_source("REF-ISO-IEC-17025-2017", where=None, relation="background")
    @_source(
        "REF-JCGM-200-2012",
        where="entry 2.41",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (www.bipm.org).",
    )
    def assess(
        self, instrument_id: str, when: date, value: float | None = None
    ) -> ValidityAssessment:
        """Check the chain of an instrument on a date.

        Args:
            instrument_id: Instrument to assess.
            when: Measurement date.
            value: Optional measured value for the range test of the
                instrument's own certificate.

        Returns:
            The assessment: ``chain incomplete`` for a missing link, a
            node without an applicable certificate or a certificate whose
            stated uncertainty differs from the node's;
            ``external evidence required`` when a selected certificate has
            no digest; otherwise ``metadata verified``.

        Raises:
            ValueError: If a number is missing or infinite.

        References:
            [REF-JCGM-200-2012, entry 2.41], [REF-ISO-IEC-17025-2017].
            No mathematical equation is evaluated.

        """
        if value is not None:
            finite_real(value, "value")
        path = self.path(instrument_id)
        problems: list[str] = []
        selected: list[str] = []
        open_evidence: list[str] = []
        for child, parent in self.missing_links():
            if child in path:
                problems.append(f"missing upstream link: {child} -> {parent}")
        for i, nid in enumerate(path):
            node = self._node(nid)
            if node.traced_to is None:
                continue
            cert = self.select_certificate(nid, when, value if i == 0 else None)
            if cert is None:
                problems.append(f"no applicable certificate for {nid} on {when}")
                continue
            selected.append(cert.certificate_id)
            if not math.isclose(
                cert.standard_uncertainty,
                node.standard_uncertainty,
                rel_tol=1e-12,
                abs_tol=0.0,
            ):
                problems.append(
                    f"{cert.certificate_id}: stated uncertainty differs from "
                    f"the node {nid}"
                )
            if not cert.digest:
                open_evidence.append(f"{cert.certificate_id}: no raw digest")
        if problems:
            state = TraceabilityState.CHAIN_INCOMPLETE
        elif open_evidence:
            state = TraceabilityState.EXTERNAL_EVIDENCE_REQUIRED
        else:
            state = TraceabilityState.METADATA_VERIFIED
        return ValidityAssessment(
            instrument_id,
            when,
            state,
            path,
            tuple(selected),
            tuple(problems + open_evidence),
            (_STANDING_NOTE,),
        )

    @_equation("EQ-MEAS-SRC-001")
    @_equation("EQ-MEAS-TRC-001")
    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def source_graph(self, instrument_ids: Iterable[str]) -> SourceGraph:
        """Return the source graph of the instruments' calibration chains.

        Every node on any chain is one campaign-scoped source; an
        instrument's observation has sensitivity one to every source on its
        path, so a shared upstream node is one latent variable.

        Args:
            instrument_ids: Instruments, one observation each.

        Returns:
            The graph, with observation IDs equal to the instrument IDs.

        Raises:
            ValueError: If an ID is unknown or a chain has a missing link
                (the upstream uncertainty would be silently dropped).

        References:
            [EQ-MEAS-TRC-001], [EQ-MEAS-SRC-001], [REF-JCGM-100-2008].

        """
        ids = list(instrument_ids)
        paths = {i: self.path(i) for i in ids}
        broken = {c for c, _ in self.missing_links()}
        for i, p in paths.items():
            if broken.intersection(p):
                raise ValueError(f"chain of {i} has a missing upstream link")
        used: dict[str, None] = {}
        for p in paths.values():
            for nid in p:
                used.setdefault(nid, None)
        sources = []
        for nid in used:
            node = self._node(nid)
            sources.append(
                MeasurementSource(
                    nid,
                    node.standard_uncertainty,
                    EvaluationType.TYPE_B,
                    SourceScope.CAMPAIGN,
                    unit=node.unit,
                    description=node.description,
                )
            )
        observations = [
            SourceObservation(i, {nid: 1.0 for nid in paths[i]}) for i in ids
        ]
        return SourceGraph(sources, observations)


# ----------------------------------------------------- recalibration risk


@dataclass(frozen=True)
class LinearDriftModel:
    """Deviation ``b0 + d t`` with a normal initial bias and drift rate.

    Args:
        initial_sd: Standard deviation of the initial bias ``b0``.
        drift_mean: Mean drift rate ``d`` per time unit.
        drift_sd: Standard deviation of the drift rate.
        tolerance: Tolerance limit on the absolute deviation.
        initial_mean: Mean of the initial bias.

    Raises:
        ValueError: If a spread or the tolerance is not positive (a spread
            may be zero when the other is positive).

    References:
        [EQ-MEAS-TRC-002], [REF-ILAC-G24-2022].

    """

    initial_sd: float
    drift_mean: float
    drift_sd: float
    tolerance: float
    initial_mean: float = 0.0

    @_source("REF-ILAC-G24-2022", where=None, relation="background")
    def __post_init__(self) -> None:
        """Validate the parameters.

        Raises:
            ValueError: If a parameter is invalid.

        References:
            [REF-ILAC-G24-2022]. No mathematical equation is evaluated.

        """
        for name in ("initial_sd", "drift_mean", "drift_sd", "tolerance"):
            require_finite_real(getattr(self, name), name=name)
        require_finite_real(self.initial_mean, name="initial_mean")
        if self.initial_sd < 0.0 or self.drift_sd < 0.0:
            raise ValueError("standard deviations must be non-negative")
        if self.initial_sd == 0.0 and self.drift_sd == 0.0:
            raise ValueError("at least one standard deviation must be positive")
        if self.tolerance <= 0.0:
            raise ValueError("tolerance must be positive")

    @_equation("EQ-MEAS-TRC-002")
    def deviation_mean(self, t: float) -> float:
        """Return the mean deviation ``b0_mean + d_mean t``.

        Args:
            t: Time since calibration, non-negative.

        Returns:
            The mean.

        References:
            [EQ-MEAS-TRC-002].

        """
        return self.initial_mean + self.drift_mean * self._time(t)

    @_equation("EQ-MEAS-TRC-002")
    def deviation_sd(self, t: float) -> float:
        """Return the standard deviation ``sqrt(s_b^2 + s_d^2 t^2)``.

        Args:
            t: Time since calibration, non-negative.

        Returns:
            The standard deviation.

        References:
            [EQ-MEAS-TRC-002].

        """
        return math.hypot(self.initial_sd, self.drift_sd * self._time(t))

    @staticmethod
    @_equation("EQ-MEAS-TRC-002")
    def _time(t: float) -> float:
        """Validate a time since calibration.

        Args:
            t: Time.

        Returns:
            The time as a float.

        References:
            [EQ-MEAS-TRC-002]. No mathematical equation is evaluated.

        """
        value = require_finite_real(t, name="t")
        if value < 0.0:
            raise ValueError("t must be non-negative")
        return value

    @_equation("EQ-MEAS-TRC-002")
    def out_of_tolerance_probability(self, t: float) -> float:
        """Return ``P(|deviation| > tolerance)`` at time ``t``.

        Args:
            t: Time since calibration, non-negative.

        Returns:
            The probability.

        References:
            [EQ-MEAS-TRC-002].

        """
        return _normal_two_sided_exceedance(
            self.deviation_mean(t), self.deviation_sd(t), self.tolerance
        )


@dataclass(frozen=True)
class IntervalRecommendation:
    """Recommended recalibration interval, for a person to review.

    Attributes:
        interval: Longest acceptable candidate, or ``None`` when even the
            shortest candidate exceeds the risk limit.
        risk_at_interval: Out-of-tolerance probability at ``interval``.
        risk_limit: The limit used.
        policy_maximum: The mandated maximum interval.
        limited_by: ``risk`` (the next candidate exceeds the limit),
            ``policy_maximum`` (candidates beyond it were excluded) or
            ``grid`` (the candidate list ended first).
        candidates: Candidate intervals considered (within the maximum).
        risks: Risk of each candidate.
        requires_review: Always ``True``; no interval is applied
            automatically.

    References:
        [EQ-MEAS-TRC-003], [REF-ILAC-G24-2022].

    """

    interval: float | None
    risk_at_interval: float | None
    risk_limit: float
    policy_maximum: float
    limited_by: str
    candidates: tuple[float, ...]
    risks: tuple[float, ...]
    requires_review: bool = True


@_equation("EQ-MEAS-TRC-003")
@_source("REF-ILAC-G24-2022", where=None, relation="background")
@_scientific_method(
    "uncertis.recalibration_interval",
    operation="measurement.drift.recalibration_scheduling",
)
def recalibration_interval(
    model: LinearDriftModel,
    *,
    risk_limit: float,
    candidates: Sequence[float],
    policy_maximum: float,
) -> IntervalRecommendation:
    """Return the longest candidate interval whose risk is within a limit.

    Candidates are scanned in increasing order and the scan stops at the
    first one over the limit, so a later candidate cannot be chosen across
    a violation. Candidates beyond ``policy_maximum`` are excluded; the
    result can never exceed it.

    Args:
        model: Drift model.
        risk_limit: Largest acceptable out-of-tolerance probability, in
            ``(0, 1)``.
        candidates: Positive candidate intervals.
        policy_maximum: Mandated maximum interval, positive.

    Returns:
        The recommendation.

    Raises:
        ValueError: If the limit, maximum or a candidate is invalid.

    References:
        [EQ-MEAS-TRC-003], [REF-ILAC-G24-2022].

    """
    if not 0.0 < require_finite_real(risk_limit, name="risk_limit") < 1.0:
        raise ValueError("risk_limit must lie in (0, 1)")
    if require_finite_real(policy_maximum, name="policy_maximum") <= 0.0:
        raise ValueError("policy_maximum must be positive")
    grid = sorted({require_finite_real(c, name="candidate") for c in candidates})
    if not grid or grid[0] <= 0.0:
        raise ValueError("candidates must be positive and non-empty")
    eligible = [c for c in grid if c <= policy_maximum]
    risks = tuple(model.out_of_tolerance_probability(c) for c in eligible)
    best: int | None = None
    exceeded = False
    for i, r in enumerate(risks):
        if r > risk_limit:
            exceeded = True
            break
        best = i
    if exceeded:
        limited = "risk"
    elif len(eligible) < len(grid):
        limited = "policy_maximum"
    else:
        limited = "grid"
    return IntervalRecommendation(
        None if best is None else eligible[best],
        None if best is None else risks[best],
        risk_limit,
        policy_maximum,
        limited,
        tuple(eligible),
        risks,
    )
