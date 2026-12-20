"""A requirement report: a conformity decision as a structured, hashable record.

A report states what was required and what was decided: the specification
(tolerance limits), the decision rule and its guard band, the measured value
and its standard uncertainty, the decision, the specific risks of that
decision for the item, the global risks of the rule for the process, the
lot risks when several items are decided together and the names of the
methods that produced the numbers. :class:`RequirementReport` renders to a
fixed text (one ``key: value`` line per field in a fixed order, floats by
their shortest round-trip form) and :meth:`RequirementReport.digest` is the
SHA-256 digest of that text, so two reports are the same record exactly when
their digests agree (derived here, [EQ-MEAS-CONF-042]).

The specific risks of a single item are those of a normal state of knowledge
of the measurand centred on the reading with the standard uncertainty (a
flat prior): the probability of conformity is
``P(L <= q <= U) = Phi((U - y) / u) - Phi((L - y) / u)``; accepting carries
the specific consumer's risk ``1 - P`` and rejecting the specific producer's
risk ``P`` [EQ-MEAS-CONF-042], [REF-JCGM-106-2012].

References:
    [EQ-MEAS-CONF-042], [EQ-MEAS-CONF-001], [EQ-MEAS-CONF-002],
    [REF-JCGM-106-2012].

"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, fields

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.engineering.risk.conformity.scalar import (
    ConformityDecision,
    conformance_probability,
    global_conformity_risks,
)
from uncertis.engineering.risk.lot.correlated import LotGlobalRisks

__all__ = [
    "RequirementReport",
    "requirement_report",
]

# a file-format identifier, kept from before the rename (ADR-0451); the method
# names a report lists keep their text as well (ADR-0452)
_HEADER = "uncertis requirement report v1"


@_equation("EQ-MEAS-CONF-042")
def _text(value: str, name: str) -> str:
    """Return a one-line string.

    Args:
        value: Candidate text.
        name: Name for error messages.

    Returns:
        The text unchanged.

    Raises:
        ValueError: If it is empty or contains a line break.

    References:
        [EQ-MEAS-CONF-042]. No mathematical equation is evaluated.

    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if "\n" in value or "\r" in value:
        raise ValueError(f"{name} must be a single line")
    return value


@_equation("EQ-MEAS-CONF-042")
def _number(value: float | None) -> str:
    """Return the stable text of a number or ``none``.

    Args:
        value: A finite float or ``None``.

    Returns:
        ``repr`` of the float with negative zero written as zero, or
        ``none``.

    References:
        [EQ-MEAS-CONF-042]. No mathematical equation is evaluated.

    """
    if value is None:
        return "none"
    return repr(float(value) + 0.0)


@_equation("EQ-MEAS-CONF-042")
def _optional(value: float | None, name: str, *, probability: bool = False) -> None:
    """Check an optional finite number.

    Args:
        value: The number or ``None``.
        name: Name for error messages.
        probability: Also require the number to lie in ``[0, 1]``.

    Raises:
        ValueError: If a number is not finite or, for a probability, outside
            ``[0, 1]``.

    References:
        [EQ-MEAS-CONF-042]. No mathematical equation is evaluated.

    """
    if value is None:
        return
    require_finite_real(value, name=name)
    if probability and not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1]")


@dataclass(frozen=True)
class RequirementReport:
    """A conformity decision with everything needed to audit it.

    Args:
        identifier: Name of the item or lot, one line.
        quantity: Name of the measurand, one line.
        unit: Unit of every limit and value, one line.
        lower: Lower tolerance limit or ``None``.
        upper: Upper tolerance limit or ``None``.
        rule: Name of the decision rule, one line.
        guard_band: Width ``w >= 0`` by which the acceptance interval is
            narrowed inside each tolerance limit.
        accept_lower: Lower acceptance limit or ``None``.
        accept_upper: Upper acceptance limit or ``None``.
        measured_value: The reading ``y``.
        standard_uncertainty: Positive standard uncertainty ``u`` of ``y``.
        decision: ``accept``, ``reject`` or ``inconclusive``.
        conformance_probability: ``P(L <= q <= U)`` given ``y`` and ``u``.
        specific_consumer_risk: ``1 - conformance_probability``, the
            consumer's risk if the item is accepted.
        specific_producer_risk: ``conformance_probability``, the producer's
            risk if the item is rejected.
        global_consumer_risk: Global consumer's risk of the rule for the
            process, or ``None`` when no process was given.
        global_producer_risk: Global producer's risk, or ``None``.
        lot_items: Number of items decided together, or ``None``.
        lot_consumer_risk: Lot consumer's risk, or ``None``.
        lot_producer_risk: Lot producer's risk, or ``None``.
        methods: Names of the methods that produced the numbers, one line
            each.

    Raises:
        ValueError: If a text has a line break, a limit pair or acceptance
            pair is reversed, a value is not finite, a probability is outside
            ``[0, 1]`` or the decision is not one of the three names.

    References:
        [EQ-MEAS-CONF-042].

    """

    identifier: str
    quantity: str
    unit: str
    lower: float | None
    upper: float | None
    rule: str
    guard_band: float
    accept_lower: float | None
    accept_upper: float | None
    measured_value: float
    standard_uncertainty: float
    decision: str
    conformance_probability: float
    specific_consumer_risk: float
    specific_producer_risk: float
    global_consumer_risk: float | None
    global_producer_risk: float | None
    lot_items: int | None
    lot_consumer_risk: float | None
    lot_producer_risk: float | None
    methods: tuple[str, ...]

    @_equation("EQ-MEAS-CONF-042")
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If a field is invalid.

        References:
            [EQ-MEAS-CONF-042]. No mathematical equation is evaluated.

        """
        for text, name in (
            (self.identifier, "identifier"),
            (self.quantity, "quantity"),
            (self.unit, "unit"),
            (self.rule, "rule"),
        ):
            _text(text, name)
        for method in self.methods:
            _text(method, "method name")
        if not self.methods:
            raise ValueError("at least one method name is required")
        for value, name in (
            (self.lower, "lower"),
            (self.upper, "upper"),
            (self.accept_lower, "accept_lower"),
            (self.accept_upper, "accept_upper"),
        ):
            _optional(value, name)
        if self.lower is None and self.upper is None:
            raise ValueError("at least one tolerance limit is required")
        for lo, hi, name in (
            (self.lower, self.upper, "tolerance"),
            (self.accept_lower, self.accept_upper, "acceptance"),
        ):
            if lo is not None and hi is not None and not lo < hi:
                raise ValueError(f"the {name} limits must be ordered")
        require_finite_real(self.guard_band, name="guard_band")
        if self.guard_band < 0.0:
            raise ValueError("guard_band must be non-negative")
        require_finite_real(self.measured_value, name="measured_value")
        if require_finite_real(self.standard_uncertainty, name="u") <= 0.0:
            raise ValueError("standard_uncertainty must be positive")
        if self.decision not in {d.value for d in ConformityDecision}:
            raise ValueError("decision must be accept, reject or inconclusive")
        for value, name in (
            (self.conformance_probability, "conformance_probability"),
            (self.specific_consumer_risk, "specific_consumer_risk"),
            (self.specific_producer_risk, "specific_producer_risk"),
            (self.global_consumer_risk, "global_consumer_risk"),
            (self.global_producer_risk, "global_producer_risk"),
            (self.lot_consumer_risk, "lot_consumer_risk"),
            (self.lot_producer_risk, "lot_producer_risk"),
        ):
            _optional(value, name, probability=True)
        if self.lot_items is not None and (
            isinstance(self.lot_items, bool)
            or not isinstance(self.lot_items, int)
            or self.lot_items < 1
        ):
            raise ValueError("lot_items must be a positive integer or None")

    @_equation("EQ-MEAS-CONF-042")
    def render(self) -> str:
        """Return the stable text of the report.

        The first line names the format version; then one ``key: value`` line
        per field in the order of the dataclass, ``methods`` as one line per
        name. The text ends with a line break and uses line feeds only.

        Returns:
            The text.

        References:
            [EQ-MEAS-CONF-042]. No mathematical equation is evaluated.

        """
        lines = [_HEADER]
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name == "methods":
                lines.extend(f"method: {name}" for name in value)
            elif isinstance(value, str):
                lines.append(f"{field.name}: {value}")
            elif isinstance(value, int) and not isinstance(value, bool):
                lines.append(f"{field.name}: {value}")
            else:
                lines.append(f"{field.name}: {_number(value)}")
        return "\n".join(lines) + "\n"

    @_equation("EQ-MEAS-CONF-042")
    def digest(self) -> str:
        """Return the SHA-256 digest of the rendered text.

        Returns:
            Sixty-four lower-case hexadecimal digits of the digest of the
            UTF-8 bytes of :meth:`render`.

        References:
            [EQ-MEAS-CONF-042]. No mathematical equation is evaluated.

        """
        return hashlib.sha256(self.render().encode("utf-8")).hexdigest()


@_equation("EQ-MEAS-CONF-001")
@_equation("EQ-MEAS-CONF-002")
@_equation("EQ-MEAS-CONF-042")
@_scientific_method(
    "uncertis.requirement_report", operation="engineering.risk.requirement_reporting"
)
def requirement_report(
    identifier: str,
    quantity: str,
    unit: str,
    *,
    measured_value: float,
    standard_uncertainty: float,
    lower: float | None = None,
    upper: float | None = None,
    guard_band: float = 0.0,
    rule: str = "accept when the reading lies in the guard-banded tolerance",
    process: tuple[float, float] | None = None,
    lot: LotGlobalRisks | None = None,
    extra_methods: Sequence[str] = (),
) -> RequirementReport:
    """Return the report of a simple acceptance rule applied to one reading.

    The acceptance interval is the tolerance interval narrowed by
    ``guard_band`` at every finite limit; the item is accepted when the
    reading lies in it. The specific risks follow from the normal state of
    knowledge ``N(y, u^2)`` through
    :func:`uncertis.engineering.risk.conformance_probability`; the global risks of the
    rule for a normal process ``(mean, sd)`` through
    :func:`uncertis.engineering.risk.global_conformity_risks`; the lot risks are copied
    from ``lot`` [EQ-MEAS-CONF-042].

    Args:
        identifier: Name of the item or lot.
        quantity: Name of the measurand.
        unit: Unit of limits and values.
        measured_value: The reading.
        standard_uncertainty: Positive standard uncertainty of the reading.
        lower: Lower tolerance limit or ``None``.
        upper: Upper tolerance limit or ``None``.
        guard_band: Non-negative guard band.
        rule: Name of the decision rule.
        process: ``(mean, sd)`` of the production process, to include global
            risks, or ``None``.
        lot: Lot risks from :func:`uncertis.engineering.risk.lot_global_risks`, or
            ``None``.
        extra_methods: Further method names to record.

    Returns:
        The report.

    Raises:
        ValueError: If the limits or the guard band leave no acceptance
            interval, or a value is invalid.

    References:
        [EQ-MEAS-CONF-042], [EQ-MEAS-CONF-001], [EQ-MEAS-CONF-002].

    """
    y = require_finite_real(measured_value, name="measured_value")
    u = require_finite_real(standard_uncertainty, name="standard_uncertainty")
    w = require_finite_real(guard_band, name="guard_band")
    if w < 0.0:
        raise ValueError("guard_band must be non-negative")
    a_lo = None if lower is None else lower + w
    a_hi = None if upper is None else upper - w
    if a_lo is not None and a_hi is not None and not a_lo < a_hi:
        raise ValueError("the guard band leaves no acceptance interval")
    p_c = conformance_probability(y, u, lower=lower, upper=upper)
    accepted = (a_lo is None or y >= a_lo) and (a_hi is None or y <= a_hi)
    methods = ["risk.conformity.conformance_probability"]
    g_cons: float | None = None
    g_prod: float | None = None
    if process is not None:
        risks = global_conformity_risks(
            process[0],
            process[1],
            u,
            lower=lower,
            upper=upper,
            accept_lower=a_lo,
            accept_upper=a_hi,
        )
        g_cons, g_prod = risks.consumer_risk, risks.producer_risk
        methods.append("risk.conformity.global_conformity_risks")
    items = l_cons = l_prod = None
    if lot is not None:
        items = sum(len(b) for b in lot.blocks)
        l_cons, l_prod = lot.consumer_risk, lot.producer_risk
        methods.append("risk.conformity_lot.lot_global_risks")
        methods.extend(f"lot block rule: {m}" for m in lot.methods)
    methods.extend(extra_methods)
    return RequirementReport(
        identifier,
        quantity,
        unit,
        lower,
        upper,
        rule,
        w,
        a_lo,
        a_hi,
        y,
        u,
        ConformityDecision.ACCEPT.value
        if accepted
        else ConformityDecision.REJECT.value,
        p_c,
        1.0 - p_c,
        p_c,
        g_cons,
        g_prod,
        items,
        l_cons,
        l_prod,
        tuple(methods),
    )
