r"""Reader and writer for the results of a digital calibration certificate.

A digital calibration certificate (DCC) is an XML document. This module reads
one subset of it, the numerical results, and writes the same subset:

- :func:`read_dcc` and :func:`read_dcc_file` return a :class:`DccDocument`
  whose :class:`DccQuantity` entries carry the quantity name, the value, the
  unit text, the expanded uncertainty, the coverage factor and the coverage
  probability of every ``dcc:quantity`` that holds an ``si:real`` element
  under ``dcc:measurementResults`` (``dcc:results`` and
  ``dcc:influenceConditions``) [EQ-MEAS-TRC-008];
- :func:`write_dcc` emits a document with the same subset, so that reading
  the output returns the same quantities.

The element and attribute names were taken from one public example
certificate (schema version 3.2.1, namespaces ``https://ptb.de/dcc`` and
``https://ptb.de/si``) read as text; the schema files themselves were not
read, so a document that is valid for the schema but uses other elements for
its numbers (lists, hybrid values, constants) is read for its ``si:real``
quantities only, and the others are counted in
:attr:`DccDocument.skipped` rather than interpreted.

Assumptions:
    Units are kept as the text of ``si:unit`` (for example
    ``\kilogram\metre\tothe(-3)``); no unit conversion or dimension check
    is done. A coverage factor and a coverage probability are reported as
    written and are not checked against each other.

Common pitfalls:
    - The reader refuses any document type declaration, so an external or
      internal entity is never defined or expanded; a document that has one
      is refused as a whole, not repaired.
    - The writer does not produce a complete certificate: there is no
      administrative data, so the output is not valid against the schema and
      must not be issued as a certificate.
    - The reader does not verify a signature or the identity of the issuer.

References:
    [REF-HACKEL-2021-DCC], [REF-PTB-DCC-MASS-SET], [REF-JCGM-100-2008],
    [EQ-MEAS-TRC-008].

"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final
from xml.parsers import expat
from xml.sax.saxutils import escape, quoteattr

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source

__all__ = [
    "DCC_NAMESPACE",
    "DCC_SCHEMA_VERSION",
    "SI_NAMESPACE",
    "DccDocument",
    "DccQuantity",
    "read_dcc",
    "read_dcc_file",
    "write_dcc",
]

#: Namespace of the ``dcc:`` elements in the example certificate.
DCC_NAMESPACE: Final = "https://ptb.de/dcc"
#: Namespace of the ``si:`` elements in the example certificate.
SI_NAMESPACE: Final = "https://ptb.de/si"
#: Schema version the writer declares (the version of the example read).
DCC_SCHEMA_VERSION: Final = "3.2.1"

_MAX_BYTES: Final = 8 * 1024 * 1024
_SECTIONS: Final = ("result", "influenceCondition")
_ILLEGAL_XML: Final = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f￾￿]")


@_source("REF-PTB-DCC-MASS-SET", where=None, relation="background")
def _dcc(name: str) -> str:
    """Return a ``dcc:`` element name in Clark notation.

    Args:
        name: Local element name.

    Returns:
        ``{namespace}name``.

    References:
        [REF-PTB-DCC-MASS-SET]. No mathematical equation is evaluated.

    """
    return f"{{{DCC_NAMESPACE}}}{name}"


@_source("REF-PTB-DCC-MASS-SET", where=None, relation="background")
def _si(name: str) -> str:
    """Return an ``si:`` element name in Clark notation.

    Args:
        name: Local element name.

    Returns:
        ``{namespace}name``.

    References:
        [REF-PTB-DCC-MASS-SET]. No mathematical equation is evaluated.

    """
    return f"{{{SI_NAMESPACE}}}{name}"


@dataclass(frozen=True)
class DccQuantity:
    """One numerical quantity of a certificate.

    Attributes:
        value: The stated value.
        unit: The text of ``si:unit`` (not interpreted).
        name: The ``dcc:name`` text of the quantity, or ``None`` when the
            element has none (the reference type then identifies it).
        ref_type: The ``refType`` attribute of the quantity, or ``""``.
        section: ``"result"`` for ``dcc:results`` and
            ``"influenceCondition"`` for ``dcc:influenceConditions``.
        group_name: The name of the enclosing ``dcc:result`` or
            ``dcc:influenceCondition``, or ``""``.
        group_ref_type: Its ``refType`` attribute, or ``""``.
        subject: The ``refId`` of the enclosing ``dcc:measurementResult``
            (the item the result refers to), or ``""``.
        measurement_name: The name of that measurement result, or ``""``.
        expanded_uncertainty: ``si:uncertainty`` of ``si:expandedUnc``, or
            ``None`` when the quantity states none.
        coverage_factor: ``si:coverageFactor``, or ``None``.
        coverage_probability: ``si:coverageProbability``, or ``None``.

    References:
        [REF-PTB-DCC-MASS-SET], [EQ-MEAS-TRC-008].

    """

    value: float
    unit: str
    name: str | None = None
    ref_type: str = ""
    section: str = "result"
    group_name: str = ""
    group_ref_type: str = ""
    subject: str = ""
    measurement_name: str = ""
    expanded_uncertainty: float | None = None
    coverage_factor: float | None = None
    coverage_probability: float | None = None

    @_equation("EQ-MEAS-TRC-008")
    def __post_init__(self) -> None:
        """Validate the numbers and the section.

        Raises:
            ValueError: If a number is not finite, an uncertainty or
                coverage factor is not positive, a coverage probability is
                outside ``(0, 1)``, the unit is empty, the section is
                unknown, or a coverage factor or probability is given
                without an expanded uncertainty.

        References:
            [EQ-MEAS-TRC-008]. No mathematical equation is evaluated.

        """
        if not math.isfinite(self.value):
            raise ValueError("value must be finite")
        if not self.unit.strip():
            raise ValueError("unit must not be empty")
        if self.section not in _SECTIONS:
            raise ValueError(f"section must be one of {_SECTIONS}")
        u = self.expanded_uncertainty
        k = self.coverage_factor
        p = self.coverage_probability
        if u is None and (k is not None or p is not None):
            raise ValueError("a coverage factor or probability needs an uncertainty")
        if u is not None and not (math.isfinite(u) and u >= 0.0):
            raise ValueError("expanded_uncertainty must be finite and non-negative")
        if k is not None and not (math.isfinite(k) and k > 0.0):
            raise ValueError("coverage_factor must be finite and positive")
        if p is not None and not 0.0 < p < 1.0:
            raise ValueError("coverage_probability must lie in (0, 1)")

    @property
    @_source("REF-PTB-DCC-MASS-SET", where=None, relation="background")
    def label(self) -> str:
        """The quantity name, or its reference type when it has no name.

        Returns:
            ``name`` if present, else ``ref_type``.

        References:
            [REF-PTB-DCC-MASS-SET]. No mathematical equation is evaluated.

        """
        return self.name if self.name else self.ref_type

    @_equation("EQ-MEAS-TRC-008")
    def standard_uncertainty(self) -> float | None:
        """Return the standard uncertainty ``U / k`` when it can be formed.

        Returns:
            ``expanded_uncertainty / coverage_factor``, or ``None`` when
            either is not stated. The coverage probability is not used and
            no distribution is assumed.

        References:
            [EQ-MEAS-TRC-008].

        """
        u = self.expanded_uncertainty
        k = self.coverage_factor
        if u is None or k is None:
            return None
        return u / k


@dataclass(frozen=True)
class DccDocument:
    """The numerical results read from a certificate.

    Attributes:
        schema_version: The ``schemaVersion`` attribute of the root, or
            ``""``.
        quantities: The quantities in document order.
        skipped: Number of ``dcc:quantity`` elements under the results that
            hold no ``si:real`` element and were therefore not read.

    References:
        [REF-PTB-DCC-MASS-SET], [EQ-MEAS-TRC-008].

    """

    schema_version: str
    quantities: tuple[DccQuantity, ...]
    skipped: int = 0

    @_source("REF-PTB-DCC-MASS-SET", where=None, relation="background")
    def select(
        self,
        *,
        ref_type: str | None = None,
        subject: str | None = None,
        section: str | None = None,
    ) -> tuple[DccQuantity, ...]:
        """Return the quantities that match every given field.

        Args:
            ref_type: Required ``refType`` of the quantity; a quantity whose
                reference type is a space-separated list matches any word.
            subject: Required ``refId`` of the measurement result.
            section: Required section.

        Returns:
            The matching quantities in document order.

        References:
            [REF-PTB-DCC-MASS-SET]. No mathematical equation is evaluated.

        """
        out = []
        for q in self.quantities:
            if ref_type is not None and ref_type not in q.ref_type.split():
                continue
            if subject is not None and q.subject != subject:
                continue
            if section is not None and q.section != section:
                continue
            out.append(q)
        return tuple(out)


@_source("REF-PTB-DCC-MASS-SET", where=None, relation="background")
def _refuse_declaration(*_: object) -> None:
    """Refuse a document type or entity declaration.

    Raises:
        ValueError: Always.

    References:
        [REF-PTB-DCC-MASS-SET]. No mathematical equation is evaluated.

    """
    raise ValueError("a DOCTYPE or entity declaration is refused")


@_source("REF-PTB-DCC-MASS-SET", where=None, relation="background")
def _text(element: ET.Element | None) -> str | None:
    """Return the stripped text of an element, or ``None`` if absent or empty.

    Args:
        element: An element or ``None``.

    Returns:
        The stripped text.

    References:
        [REF-PTB-DCC-MASS-SET]. No mathematical equation is evaluated.

    """
    if element is None or element.text is None:
        return None
    text = element.text.strip()
    return text or None


@_source("REF-PTB-DCC-MASS-SET", where=None, relation="background")
def _name(parent: ET.Element) -> str | None:
    """Return the first ``dcc:name/dcc:content`` text of an element.

    Args:
        parent: The element that holds a ``dcc:name``.

    Returns:
        The text of the first ``dcc:content``, or ``None``.

    References:
        [REF-PTB-DCC-MASS-SET]. No mathematical equation is evaluated.

    """
    return _text(parent.find(f"{_dcc('name')}/{_dcc('content')}"))


@_source("REF-PTB-DCC-MASS-SET", where=None, relation="background")
def _number(element: ET.Element | None, what: str) -> float | None:
    """Parse the text of an element as a finite real number.

    Args:
        element: The element, or ``None``.
        what: Name used in the error message.

    Returns:
        The number, or ``None`` when the element is absent.

    Raises:
        ValueError: If the text is empty, not a number or not finite.

    References:
        [REF-PTB-DCC-MASS-SET]. No mathematical equation is evaluated.

    """
    if element is None:
        return None
    text = _text(element)
    if text is None:
        raise ValueError(f"{what} is empty")
    try:
        number = float(text)
    except ValueError:
        raise ValueError(f"{what} is not a number: {text!r}") from None
    if not math.isfinite(number):
        raise ValueError(f"{what} must be finite")
    return number


@_equation("EQ-MEAS-TRC-008")
@_source("REF-PTB-DCC-MASS-SET", where=None, relation="background")
def _read_quantity(
    quantity: ET.Element,
    *,
    section: str,
    group_name: str,
    group_ref_type: str,
    subject: str,
    measurement_name: str,
) -> DccQuantity | None:
    """Read one ``dcc:quantity``; ``None`` if it holds no ``si:real``.

    Args:
        quantity: The ``dcc:quantity`` element.
        section: Section of the enclosing group.
        group_name: Name of the enclosing group.
        group_ref_type: ``refType`` of the enclosing group.
        subject: ``refId`` of the measurement result.
        measurement_name: Name of the measurement result.

    Returns:
        The quantity, or ``None``.

    Raises:
        ValueError: If a required ``si:value`` or ``si:unit`` is missing or a
            number is invalid.

    References:
        [REF-PTB-DCC-MASS-SET], [EQ-MEAS-TRC-008].

    """
    real = quantity.find(_si("real"))
    if real is None:
        return None
    value = _number(real.find(_si("value")), "si:value")
    unit = _text(real.find(_si("unit")))
    if value is None or unit is None:
        raise ValueError("an si:real needs an si:value and an si:unit")
    u = k = p = None
    expanded = real.find(_si("expandedUnc"))
    if expanded is not None:
        u = _number(expanded.find(_si("uncertainty")), "si:uncertainty")
        if u is None:
            raise ValueError("si:expandedUnc needs an si:uncertainty")
        k = _number(expanded.find(_si("coverageFactor")), "si:coverageFactor")
        p = _number(expanded.find(_si("coverageProbability")), "si:coverageProbability")
    return DccQuantity(
        value=value,
        unit=unit,
        name=_name(quantity),
        ref_type=quantity.get("refType", ""),
        section=section,
        group_name=group_name,
        group_ref_type=group_ref_type,
        subject=subject,
        measurement_name=measurement_name,
        expanded_uncertainty=u,
        coverage_factor=k,
        coverage_probability=p,
    )


@_equation("EQ-MEAS-TRC-008")
@_source("REF-HACKEL-2021-DCC", where=None, relation="background")
@_source("REF-PTB-DCC-MASS-SET", where=None, relation="background")
@_scientific_method(
    "uncertis.read_dcc", operation="measurement.traceability.dcc_results_read"
)
def read_dcc(source: str | bytes, *, max_bytes: int = _MAX_BYTES) -> DccDocument:
    """Read the numerical results of a certificate from XML text.

    Only ``dcc:measurementResults`` is read: for each ``dcc:measurementResult``
    the quantities under ``dcc:results/dcc:result/dcc:data`` and under
    ``dcc:influenceConditions/dcc:influenceCondition/dcc:data``.

    Args:
        source: The document as text or bytes.
        max_bytes: Largest accepted size in bytes (default 8 MiB).

    Returns:
        The document.

    Raises:
        ValueError: If the document is larger than ``max_bytes``, has a
            DOCTYPE or entity declaration, is not well-formed XML, does not
            have a ``dcc:digitalCalibrationCertificate`` root in the
            expected namespace, has no ``dcc:measurementResults``, or holds
            an invalid ``si:real``.

    References:
        [REF-PTB-DCC-MASS-SET], [REF-HACKEL-2021-DCC], [EQ-MEAS-TRC-008].

    """
    size = len(source.encode("utf-8")) if isinstance(source, str) else len(source)
    if size > max_bytes:
        raise ValueError(f"the document is larger than {max_bytes} bytes")
    scanner = expat.ParserCreate()
    scanner.StartDoctypeDeclHandler = _refuse_declaration
    scanner.EntityDeclHandler = _refuse_declaration
    try:
        scanner.Parse(source, True)
        root = ET.fromstring(source)
    except (expat.ExpatError, ET.ParseError) as error:
        raise ValueError(f"not well-formed XML: {error}") from None
    if root.tag != _dcc("digitalCalibrationCertificate"):
        raise ValueError("the root is not dcc:digitalCalibrationCertificate")
    results = root.find(_dcc("measurementResults"))
    if results is None:
        raise ValueError("the certificate has no dcc:measurementResults")
    out: list[DccQuantity] = []
    skipped = 0
    for result in results.findall(_dcc("measurementResult")):
        subject = result.get("refId", "")
        measurement_name = _name(result) or ""
        for section, container, item in (
            ("influenceCondition", "influenceConditions", "influenceCondition"),
            ("result", "results", "result"),
        ):
            for group in result.findall(f"{_dcc(container)}/{_dcc(item)}"):
                data = group.find(_dcc("data"))
                if data is None:
                    continue
                for quantity in data.findall(_dcc("quantity")):
                    read = _read_quantity(
                        quantity,
                        section=section,
                        group_name=_name(group) or "",
                        group_ref_type=group.get("refType", ""),
                        subject=subject,
                        measurement_name=measurement_name,
                    )
                    if read is None:
                        skipped += 1
                    else:
                        out.append(read)
    return DccDocument(root.get("schemaVersion", ""), tuple(out), skipped)


@_equation("EQ-MEAS-TRC-008")
@_source("REF-PTB-DCC-MASS-SET", where=None, relation="background")
@_scientific_method(
    "uncertis.read_dcc_file", operation="measurement.traceability.dcc_results_read"
)
def read_dcc_file(path: str | Path, *, max_bytes: int = _MAX_BYTES) -> DccDocument:
    """Read a certificate file with :func:`read_dcc`.

    The size is checked before the file is read.

    Args:
        path: File path.
        max_bytes: Largest accepted size in bytes.

    Returns:
        The document.

    Raises:
        ValueError: As :func:`read_dcc`, and if the file is too large.

    References:
        [REF-PTB-DCC-MASS-SET], [EQ-MEAS-TRC-008].

    """
    file = Path(path)
    if file.stat().st_size > max_bytes:
        raise ValueError(f"the file is larger than {max_bytes} bytes")
    return read_dcc(file.read_bytes(), max_bytes=max_bytes)


@_source("REF-PTB-DCC-MASS-SET", where=None, relation="background")
def _xml_text(text: str, what: str) -> str:
    """Return escaped element text, refusing characters XML cannot hold.

    Args:
        text: Text to write.
        what: Name used in the error message.

    Returns:
        The escaped text.

    Raises:
        ValueError: If the text holds a control character XML 1.0 forbids.

    References:
        [REF-PTB-DCC-MASS-SET]. No mathematical equation is evaluated.

    """
    if _ILLEGAL_XML.search(text):
        raise ValueError(f"{what} holds a character XML cannot represent")
    return escape(text)


@_source("REF-PTB-DCC-MASS-SET", where=None, relation="background")
def _xml_attribute(text: str, what: str) -> str:
    """Return a quoted attribute value, refusing forbidden characters.

    Args:
        text: Attribute value.
        what: Name used in the error message.

    Returns:
        The quoted and escaped value.

    Raises:
        ValueError: If the text holds a control character XML 1.0 forbids.

    References:
        [REF-PTB-DCC-MASS-SET]. No mathematical equation is evaluated.

    """
    if _ILLEGAL_XML.search(text):
        raise ValueError(f"{what} holds a character XML cannot represent")
    return quoteattr(text)


@_source("REF-PTB-DCC-MASS-SET", where=None, relation="background")
def _real_lines(q: DccQuantity, pad: str) -> list[str]:
    """Return the lines of one ``si:real`` element.

    Args:
        q: The quantity.
        pad: Indentation of the ``si:real`` element.

    Returns:
        The lines; numbers are written with ``repr`` so that they read back
        exactly.

    References:
        [REF-PTB-DCC-MASS-SET]. No mathematical equation is evaluated.

    """
    lines = [
        f"{pad}<si:real>",
        f"{pad}  <si:value>{q.value!r}</si:value>",
        f"{pad}  <si:unit>{_xml_text(q.unit, 'unit')}</si:unit>",
    ]
    if q.expanded_uncertainty is not None:
        lines.append(f"{pad}  <si:expandedUnc>")
        lines.append(
            f"{pad}    <si:uncertainty>{q.expanded_uncertainty!r}</si:uncertainty>"
        )
        if q.coverage_factor is not None:
            lines.append(
                f"{pad}    <si:coverageFactor>{q.coverage_factor!r}</si:coverageFactor>"
            )
        if q.coverage_probability is not None:
            lines.append(
                f"{pad}    <si:coverageProbability>"
                f"{q.coverage_probability!r}</si:coverageProbability>"
            )
        lines.append(f"{pad}  </si:expandedUnc>")
    lines.append(f"{pad}</si:real>")
    return lines


@_source("REF-PTB-DCC-MASS-SET", where=None, relation="background")
def _name_lines(name: str, pad: str) -> list[str]:
    """Return the lines of a ``dcc:name`` element.

    Args:
        name: Name text.
        pad: Indentation.

    Returns:
        Three lines.

    References:
        [REF-PTB-DCC-MASS-SET]. No mathematical equation is evaluated.

    """
    return [
        f"{pad}<dcc:name>",
        f"{pad}  <dcc:content>{_xml_text(name, 'name')}</dcc:content>",
        f"{pad}</dcc:name>",
    ]


@_equation("EQ-MEAS-TRC-008")
@_source("REF-PTB-DCC-MASS-SET", where=None, relation="background")
@_scientific_method(
    "uncertis.write_dcc", operation="measurement.traceability.dcc_results_write"
)
def write_dcc(
    quantities: Sequence[DccQuantity], *, schema_version: str = DCC_SCHEMA_VERSION
) -> str:
    """Write quantities as the results subset of a certificate.

    Quantities are grouped by consecutive equal ``(subject,
    measurement_name)`` into measurement results, and inside each of them by
    consecutive equal ``(section, group_name, group_ref_type)`` into groups.
    Influence conditions are written before results, which is the order of the
    example read. Reading the output with :func:`read_dcc` returns the same
    quantities when the input is already in that order.

    Args:
        quantities: Quantities to write.
        schema_version: Value of the ``schemaVersion`` attribute.

    Returns:
        The XML text with a declaration, without administrative data (the
        output is not a complete certificate).

    Raises:
        ValueError: If a text holds a character XML cannot represent.

    References:
        [REF-PTB-DCC-MASS-SET], [EQ-MEAS-TRC-008].

    """
    blocks: list[tuple[tuple[str, str], list[DccQuantity]]] = []
    for q in quantities:
        key = (q.subject, q.measurement_name)
        if blocks and blocks[-1][0] == key:
            blocks[-1][1].append(q)
        else:
            blocks.append((key, [q]))
    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        f'<dcc:digitalCalibrationCertificate xmlns:dcc="{DCC_NAMESPACE}" '
        f'xmlns:si="{SI_NAMESPACE}" '
        f"schemaVersion={_xml_attribute(schema_version, 'schema_version')}>",
        "  <dcc:measurementResults>",
    ]
    for (subject, measurement_name), members in blocks:
        attribute = f" refId={_xml_attribute(subject, 'subject')}" if subject else ""
        lines.append(f"    <dcc:measurementResult{attribute}>")
        if measurement_name:
            lines += _name_lines(measurement_name, "      ")
        for section, container, item in (
            ("influenceCondition", "influenceConditions", "influenceCondition"),
            ("result", "results", "result"),
        ):
            chosen = [q for q in members if q.section == section]
            if not chosen:
                continue
            lines.append(f"      <dcc:{container}>")
            groups: list[tuple[tuple[str, str], list[DccQuantity]]] = []
            for q in chosen:
                gkey = (q.group_name, q.group_ref_type)
                if groups and groups[-1][0] == gkey:
                    groups[-1][1].append(q)
                else:
                    groups.append((gkey, [q]))
            for (group_name, group_ref), items in groups:
                ref = (
                    f" refType={_xml_attribute(group_ref, 'group_ref_type')}"
                    if group_ref
                    else ""
                )
                lines.append(f"        <dcc:{item}{ref}>")
                if group_name:
                    lines += _name_lines(group_name, "          ")
                lines.append("          <dcc:data>")
                for q in items:
                    qref = (
                        f" refType={_xml_attribute(q.ref_type, 'ref_type')}"
                        if q.ref_type
                        else ""
                    )
                    lines.append(f"            <dcc:quantity{qref}>")
                    if q.name:
                        lines += _name_lines(q.name, "              ")
                    lines += _real_lines(q, "              ")
                    lines.append("            </dcc:quantity>")
                lines.append("          </dcc:data>")
                lines.append(f"        </dcc:{item}>")
            lines.append(f"      </dcc:{container}>")
        lines.append("    </dcc:measurementResult>")
    lines += ["  </dcc:measurementResults>", "</dcc:digitalCalibrationCertificate>", ""]
    return "\n".join(lines)
