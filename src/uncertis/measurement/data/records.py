"""Indication records imported from CSV, with their source identifiers.

Each row of an indication file becomes an immutable
:class:`IndicationRecord`: the raw indication is kept as recorded, never
replaced by a corrected value, and an empty cell is a missing indication,
never zero. Units must be registered symbols of
:mod:`uncertis.core.units`; source identifiers link a record to the
scoped sources of a :class:`uncertis.uq.SourceGraph`.

Required columns: ``record_id``, ``run_id``, ``reference``,
``indication``, ``unit``. Optional columns: ``source_ids`` (separated by
``;``), ``timestamp`` (kept as text) and ``status`` (for example
``ok``, ``saturated`` or ``expired-calibration``).

References:
    [REF-JCGM-200-2012, entries 4.1 and 2.9], [REF-JCGM-100-2008].

"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core.units import unit as lookup_unit
from uncertis.measurement.data.limits import (
    ResourceLimitError,
    ResourceLimits,
    read_text_limited,
)

REQUIRED_COLUMNS: tuple[str, ...] = (
    "record_id",
    "run_id",
    "reference",
    "indication",
    "unit",
)
"""Columns every indication file must have."""


@dataclass(frozen=True)
class IndicationRecord:
    """One recorded indication (VIM 4.1) against a reference value.

    Args:
        record_id: Unique identifier of the row.
        run_id: Identifier of the run, matching a planned run.
        reference: Reference value applied in this run.
        indication: Raw indication, or ``None`` if the cell was empty.
        unit: Registered unit symbol of the indication.
        source_ids: Identifiers of the measurement sources this record
            depends on.
        timestamp: Time stamp as recorded, or empty text.
        status: Recorded status, ``"ok"`` by default.
        line: Line number in the file (1 is the header).

    References:
        [REF-JCGM-200-2012, entry 4.1]. No mathematical equation is
        evaluated.

    """

    record_id: str
    run_id: str
    reference: float
    indication: float | None
    unit: str
    source_ids: tuple[str, ...] = ()
    timestamp: str = ""
    status: str = "ok"
    line: int = 0

    @property
    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def is_complete(self) -> bool:
        """Return whether the indication is present and the status is ``ok``.

        References:
            [REF-JCGM-100-2008]. No mathematical equation is
            evaluated.

        """
        return self.indication is not None and self.status == "ok"


@dataclass(frozen=True)
class IndicationTable:
    """The records of one indication file, in file order.

    Args:
        records: Records with unique identifiers.
        source: Description of where the data came from (path or
            ``"<text>"``).

    References:
        [REF-JCGM-200-2012, entry 4.1]. No mathematical equation is
        evaluated.

    """

    records: tuple[IndicationRecord, ...]
    source: str = "<text>"

    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def complete(self) -> tuple[IndicationRecord, ...]:
        """Return the records with an indication and status ``ok``.

        Returns:
            The usable records, in file order.

        References:
            [REF-JCGM-100-2008]. No mathematical equation is
            evaluated.

        """
        return tuple(r for r in self.records if r.is_complete)

    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def excluded(self) -> tuple[IndicationRecord, ...]:
        """Return the records that are missing or flagged, with their reason kept.

        Returns:
            The records not returned by :meth:`complete`.

        References:
            [REF-JCGM-100-2008]. No mathematical equation is
            evaluated.

        """
        return tuple(r for r in self.records if not r.is_complete)

    @_source("REF-JCGM-100-2008", where=None, relation="background")
    def content_hash(self) -> str:
        """Return the SHA-256 of the records in canonical JSON.

        Returns:
            Hexadecimal digest.

        References:
            [REF-JCGM-100-2008]. No mathematical equation is
            evaluated.

        """
        rows = [
            [
                r.record_id,
                r.run_id,
                r.reference,
                r.indication,
                r.unit,
                list(r.source_ids),
                r.timestamp,
                r.status,
            ]
            for r in self.records
        ]
        text = json.dumps(rows, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


@_equation("EQ-MEAS-QC-008")
@_source(
    "REF-JCGM-200-2012",
    where="entry 4.1",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (www.bipm.org).",
)
@_scientific_method(
    "uncertis.read_indications_csv", operation="measurement.data.indication_csv_table"
)
def read_indications_csv(
    data: str | Path,
    *,
    source: str | None = None,
    limits: ResourceLimits | None = None,
) -> IndicationTable:
    """Read an indication file under resource limits.

    Args:
        data: A :class:`~pathlib.Path` to a UTF-8 CSV file, or the CSV text
            itself.
        source: Optional description stored with the table; defaults to the
            path or ``"<text>"``.
        limits: Resource limits for the size in bytes, the number of rows
            (header included), the number of columns and the length of a
            field; ``None`` applies the default :class:`ResourceLimits`
            [EQ-MEAS-QC-008]. A file is measured before it is read.

    Returns:
        The table, in file order.

    Raises:
        ResourceLimitError: If the input exceeds a limit; reading stops at
            the first violation.
        ValueError: If a required column is missing, a record ID repeats, a
            number is not finite, a reference is empty, or a unit is not
            registered.

    References:
        [REF-JCGM-200-2012, entry 4.1], [EQ-MEAS-QC-008]. No mathematical
        equation is evaluated.

    """
    bounds = limits or ResourceLimits()
    text = read_text_limited(data, bounds)
    where = source or (str(data) if isinstance(data, Path) else "<text>")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    try:
        header = reader.fieldnames or []
    except csv.Error as error:
        raise _limit_error(error, reader.line_num) from None
    _check_columns(header, bounds, reader.line_num)
    missing = [c for c in REQUIRED_COLUMNS if c not in header]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    records: list[IndicationRecord] = []
    seen: set[str] = set()
    for count, row in enumerate(_limited_rows(reader), start=2):
        if count > bounds.max_rows:
            raise ResourceLimitError(f"more than {bounds.max_rows} rows")
        line = reader.line_num
        _check_row(row, bounds, line)
        rid = (row["record_id"] or "").strip()
        if not rid:
            raise ValueError(f"line {line}: empty record_id")
        if rid in seen:
            raise ValueError(f"line {line}: repeated record_id {rid!r}")
        seen.add(rid)
        ref_text = (row["reference"] or "").strip()
        if not ref_text:
            raise ValueError(f"line {line}: empty reference value")
        reference = require_finite_real(
            float(ref_text), name=f"reference (line {line})"
        )
        ind_text = (row["indication"] or "").strip()
        indication = (
            None
            if not ind_text
            else require_finite_real(float(ind_text), name=f"indication (line {line})")
        )
        symbol = (row["unit"] or "").strip()
        try:
            lookup_unit(symbol)
        except KeyError as error:
            raise ValueError(f"line {line}: {error.args[0]}") from None
        ids = tuple(
            s.strip() for s in (row.get("source_ids") or "").split(";") if s.strip()
        )
        records.append(
            IndicationRecord(
                rid,
                (row["run_id"] or "").strip(),
                reference,
                indication,
                symbol,
                ids,
                (row.get("timestamp") or "").strip(),
                (row.get("status") or "ok").strip() or "ok",
                line,
            )
        )
    return IndicationTable(tuple(records), where)


@_equation("EQ-MEAS-QC-008")
def _limit_error(error: csv.Error, line: int) -> Exception:
    """Translate a CSV parser error into a limit error or ``ValueError``.

    Args:
        error: The error raised by the :mod:`csv` module.
        line: Line number reached.

    Returns:
        :class:`ResourceLimitError` for the parser's own field-size limit,
        otherwise :class:`ValueError`.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    if "field larger than field limit" in str(error):
        return ResourceLimitError(f"line {line}: {error}")
    return ValueError(f"line {line}: malformed CSV: {error}")


@_equation("EQ-MEAS-QC-008")
def _limited_rows(reader: csv.DictReader[str]) -> Iterator[dict[str | Any, Any]]:
    """Yield the rows of a reader, translating parser errors.

    Args:
        reader: The dictionary reader.

    Yields:
        The rows.

    Raises:
        ResourceLimitError: If the parser refuses an oversized field.
        ValueError: If the CSV is malformed.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    iterator = iter(reader)
    while True:
        try:
            row = next(iterator)
        except StopIteration:
            return
        except csv.Error as error:
            raise _limit_error(error, reader.line_num) from None
        yield row


@_equation("EQ-MEAS-QC-008")
def _check_columns(header: Sequence[str], limits: ResourceLimits, line: int) -> None:
    """Refuse a header with too many or too long column names.

    Args:
        header: Column names.
        limits: Resource limits.
        line: Line number for the message.

    Raises:
        ResourceLimitError: If a limit is exceeded.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    if len(header) > limits.max_columns:
        raise ResourceLimitError(
            f"line {line}: {len(header)} columns, limit is {limits.max_columns}"
        )
    if any(len(name) > limits.max_field_length for name in header):
        raise ResourceLimitError(f"line {line}: a column name exceeds the field limit")


@_equation("EQ-MEAS-QC-008")
def _check_row(row: dict[Any, Any], limits: ResourceLimits, line: int) -> None:
    """Refuse a row with too many cells or an overlong field.

    Args:
        row: One parsed row (extra cells sit under the ``None`` key).
        limits: Resource limits.
        line: Line number for the message.

    Raises:
        ResourceLimitError: If a limit is exceeded.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    extra = row.get(None) or []
    if len(row) - (1 if None in row else 0) + len(extra) > limits.max_columns:
        raise ResourceLimitError(f"line {line}: more than {limits.max_columns} columns")
    for cell in [*row.values(), *extra]:
        if isinstance(cell, str) and len(cell) > limits.max_field_length:
            raise ResourceLimitError(
                f"line {line}: a field of {len(cell)} characters, "
                f"limit is {limits.max_field_length}"
            )


@_source(
    "REF-JCGM-200-2012",
    where="entry 4.1",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (www.bipm.org).",
)
@_scientific_method(
    "uncertis.records_to_csv", operation="measurement.data.indication_csv_serialization"
)
def records_to_csv(records: Sequence[IndicationRecord]) -> str:
    """Write records back to CSV text with every column.

    Args:
        records: Records to write.

    Returns:
        CSV text that :func:`read_indications_csv` reads back to equal
        records (line numbers aside).

    References:
        [REF-JCGM-200-2012, entry 4.1]. No mathematical equation is
        evaluated.

    """
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow([*REQUIRED_COLUMNS, "source_ids", "timestamp", "status"])
    for r in records:
        writer.writerow(
            [
                r.record_id,
                r.run_id,
                repr(r.reference),
                "" if r.indication is None else repr(r.indication),
                r.unit,
                ";".join(r.source_ids),
                r.timestamp,
                r.status,
            ]
        )
    return out.getvalue()
