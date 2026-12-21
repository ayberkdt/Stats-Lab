"""Offline CSV reader that checks a file against its dataset manifest.

:func:`read_dataset_csv` reads one raw file named by a
:class:`~uncertis.measurement.data.dataset_manifest.DatasetManifest`, checks its
size and SHA-256 on the very bytes it parses, checks the header (and an
optional units row) against the declared schema, and returns an
:class:`IngestTable`. Everything is explicit: the delimiter, the decimal
mark, the type and unit of every column and the tokens that mean "missing".
A missing cell is kept distinct from zero and from an invalid cell; invalid
cells are refused or reported with their record number, column and text;
repeated row identifiers and repeated keys (for example a repeated
timestamp) are reported. Only the standard library is used and nothing is
fetched. A numeric column can be turned into an
:class:`~uncertis.core.evidence_records.ObservationBatch`.

Experimental (unreleased; ADR-0355).

References:
    [REF-NIST-FIPS-180-4], [REF-JCGM-200-2012]. Equations
    [EQ-MEAS-OBS-005], [EQ-MEAS-QC-008].

"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.evidence_records import (
    ObservationBatch,
    canonical_json,
    sha256_digest,
)
from uncertis.measurement.data.dataset_manifest import ColumnSpec, DatasetManifest
from uncertis.measurement.data.limits import (
    ResourceLimits,
    read_csv_rows_limited,
    read_text_limited,
)

__all__ = [
    "PARSER_CSV",
    "PARSER_JSONL",
    "PARSER_TSV",
    "CsvFormat",
    "DatasetFormatError",
    "DuplicateGroup",
    "IngestRow",
    "IngestTable",
    "InvalidCell",
    "read_dataset_csv",
]

_FLOAT = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", re.ASCII)
_INT = re.compile(r"[+-]?[0-9]+", re.ASCII)
_INVALID_POLICIES = ("refuse", "report")
_DUPLICATE_POLICIES = ("report", "refuse")

# parser names are file-format identifiers kept from before the rename (ADR-0451)
PARSER_CSV = "uncertis.measurement.dataset_csv"
"""Parser name that declares comma-separated (or other delimited) text."""

PARSER_TSV = "uncertis.measurement.dataset_tsv"
"""Parser name that declares tab-separated text."""

PARSER_JSONL = "uncertis.measurement.dataset_jsonl"
"""Parser name that declares JSON Lines."""

DECLARED_FORMATS = {PARSER_CSV: "csv", PARSER_TSV: "tsv", PARSER_JSONL: "jsonl"}
"""Text format that each declaring parser name stands for."""

_BOM = chr(0xFEFF)
"""Byte order mark that a spreadsheet export may put before the header."""

OK = "ok"
MISSING = "missing"
INVALID = "invalid"


class DatasetFormatError(ValueError):
    """The text format of a read does not match the one the manifest declares.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """


@dataclass(frozen=True)
class CsvFormat:
    """Explicit text format of a CSV file.

    Attributes:
        delimiter: One-character field delimiter.
        decimal: Decimal mark, ``"."`` or ``","``; with ``","`` a cell that
            contains a point is invalid, so ``1.234,5`` style thousands
            separators are never guessed.
        units_row: Whether the line after the header holds unit symbols,
            which are compared with the manifest.
        id_column: Column that holds the row identifier, or empty to number
            rows ``row-1``, ``row-2``, ... in file order.
        key_columns: Columns whose combined value must be unique (for
            example a timestamp); repeats are reported as duplicates.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """

    delimiter: str = ","
    decimal: str = "."
    units_row: bool = False
    id_column: str = ""
    key_columns: tuple[str, ...] = ()

    @classmethod
    @_equation("EQ-MEAS-QC-008")
    def tsv(
        cls,
        *,
        units_row: bool = False,
        id_column: str = "",
        key_columns: tuple[str, ...] = (),
    ) -> CsvFormat:
        """Return the format of a tab-separated file.

        Tab-separated text is the CSV route with a tab as delimiter, read by
        the same parser (so the quoting rules of the ``csv`` module apply and
        a decimal point is used), not a second reader.

        Args:
            units_row: Whether the line after the header holds unit symbols.
            id_column: Column that holds the row identifier, or empty.
            key_columns: Columns whose combined value must be unique.

        Returns:
            The format whose delimiter is a tab character.

        Raises:
            ValueError: If ``key_columns`` is one text instead of a tuple.

        References:
            [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

        """
        if isinstance(key_columns, str):
            raise ValueError("key_columns must be a tuple of names, not one text")
        return cls("\t", ".", units_row, id_column, tuple(key_columns))

    @_equation("EQ-MEAS-QC-008")
    def as_dict(self) -> dict[str, Any]:
        """Return the format as plain data, for example for a cache key.

        References:
            [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

        """
        return {
            "delimiter": self.delimiter,
            "decimal": self.decimal,
            "units_row": self.units_row,
            "id_column": self.id_column,
            "key_columns": list(self.key_columns),
        }

    @_equation("EQ-MEAS-QC-008")
    def __post_init__(self) -> None:
        """Validate the delimiter, decimal mark and key columns.

        Raises:
            ValueError: If the delimiter is not one visible character, the
                decimal mark is not ``.`` or ``,``, or the two coincide.

        References:
            [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

        """
        if len(self.delimiter) != 1 or self.delimiter in '\r\n"':
            raise ValueError("delimiter must be one character, not a quote or newline")
        if self.decimal not in (".", ","):
            raise ValueError("decimal must be '.' or ','")
        if self.delimiter == self.decimal:
            raise ValueError("delimiter and decimal mark must differ")
        object.__setattr__(self, "key_columns", tuple(self.key_columns))


@dataclass(frozen=True)
class InvalidCell:
    """One cell (or whole row) that could not be read.

    Attributes:
        record: Record number in the file; 1 is the header.
        column: Column name, or ``"<row>"`` for a malformed whole row.
        text: The cell text as written.
        reason: Why it was refused.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """

    record: int
    column: str
    text: str
    reason: str


@dataclass(frozen=True)
class IngestRow:
    """One parsed data row.

    Attributes:
        row_id: Row identifier (the id column, or ``row-<n>``).
        record: Record number in the file; 1 is the header.
        values: One value per column: ``float``, ``int``, ``str`` or
            ``None`` for a missing or invalid cell.
        states: One of ``"ok"``, ``"missing"``, ``"invalid"`` per column.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """

    row_id: str
    record: int
    values: tuple[Any, ...]
    states: tuple[str, ...]


@dataclass(frozen=True)
class DuplicateGroup:
    """Rows that share an identifier or key.

    Attributes:
        columns: The columns compared.
        key: The shared values as text (``100`` and ``100.0`` are one
            float value, ``1`` and ``01`` one integer).
        row_ids: Identifiers of the rows, in file order.
        records: Their record numbers.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """

    columns: tuple[str, ...]
    key: tuple[str, ...]
    row_ids: tuple[str, ...]
    records: tuple[int, ...]


@dataclass(frozen=True)
class IngestTable:
    """Rows read from a verified file, with what was missing or invalid.

    Attributes:
        dataset_id: Identifier from the manifest.
        manifest_digest: Digest of the manifest the file was checked against.
        file_path: Relative path of the file.
        file_sha256: Hash of the bytes that were parsed.
        columns: Declared columns.
        rows: Parsed rows in file order.
        invalid: Cells and rows that were refused (empty if none).
        rejected_rows: Number of rows dropped as malformed.
        duplicates: Repeated identifiers and repeated keys.

    References:
        [REF-NIST-FIPS-180-4], [EQ-MEAS-QC-008]. No mathematical equation is
        evaluated.

    """

    dataset_id: str
    manifest_digest: str
    file_path: str
    file_sha256: str
    columns: tuple[ColumnSpec, ...]
    rows: tuple[IngestRow, ...]
    invalid: tuple[InvalidCell, ...]
    rejected_rows: int
    duplicates: tuple[DuplicateGroup, ...]

    @_equation("EQ-MEAS-QC-008")
    def column_index(self, name: str) -> int:
        """Return the position of a column.

        Args:
            name: Column name.

        Raises:
            ValueError: If the column is unknown.

        References:
            [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

        """
        for i, column in enumerate(self.columns):
            if column.name == name:
                return i
        raise ValueError(f"unknown column {name!r}")

    @_equation("EQ-MEAS-QC-008")
    def column(self, name: str) -> tuple[Any, ...]:
        """Return the values of one column; missing and invalid are ``None``.

        Args:
            name: Column name.

        References:
            [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

        """
        i = self.column_index(name)
        return tuple(row.values[i] for row in self.rows)

    @_equation("EQ-MEAS-QC-008")
    def count(self, name: str, state: str) -> int:
        """Count the cells of a column in a state.

        Args:
            name: Column name.
            state: ``"ok"``, ``"missing"`` or ``"invalid"``.

        References:
            [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

        """
        i = self.column_index(name)
        return sum(1 for row in self.rows if row.states[i] == state)

    @_source(
        "REF-NIST-FIPS-180-4",
        where="Section 6.2",
        review="locator_checked",
        relation="background",
    )
    def _row_digests(self) -> list[str]:
        """Return the digest of every row without its position.

        References:
            [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

        """
        return [
            sha256_digest(canonical_json([r.row_id, list(r.values), list(r.states)]))
            for r in self.rows
        ]

    @_source(
        "REF-NIST-FIPS-180-4",
        where="Section 6.2",
        review="locator_checked",
        relation="background",
    )
    def content_digest(self) -> str:
        """Return a digest of the rows in file order.

        References:
            [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

        """
        return sha256_digest(canonical_json(self._row_digests()))

    @_source(
        "REF-NIST-FIPS-180-4",
        where="Section 6.2",
        review="locator_checked",
        relation="background",
    )
    def order_free_digest(self) -> str:
        """Return a digest that does not depend on the order of the rows.

        Two files that hold the same rows (same identifiers and values) in a
        different order have the same value here and different
        :meth:`content_digest` values. Rows are identified by their row
        identifier, so the file needs an ``id_column``; the numbered
        identifiers ``row-<n>`` follow the file order.

        References:
            [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

        """
        return sha256_digest(canonical_json(sorted(self._row_digests())))

    @_equation("EQ-MEAS-OBS-004")
    @_equation("EQ-MEAS-OBS-005")
    def to_observation_batch(
        self,
        value_column: str,
        *,
        batch_id: str,
        provenance_ids: Sequence[str] = (),
    ) -> ObservationBatch:
        """Return one numeric column as an observation batch.

        A missing cell becomes a missing value (``None``), never zero. The
        unit is the declared unit of the column.

        Args:
            value_column: A ``float`` or ``int`` column.
            batch_id: Identifier of the batch.
            provenance_ids: Provenance node identifiers to attach, for
                example ``manifest.as_provenance_node().node_id``.

        Returns:
            The batch, with the row identifiers as observation identifiers.

        Raises:
            ValueError: If the column is not numeric, a malformed row was
                dropped, the column contains an invalid cell, or row
                identifiers repeat.

        References:
            [EQ-MEAS-OBS-004], [EQ-MEAS-OBS-005]. No mathematical equation is
            evaluated.

        """
        i = self.column_index(value_column)
        spec = self.columns[i]
        if spec.dtype == "text":
            raise ValueError(f"column {value_column!r} is text, not numeric")
        if self.rejected_rows:
            raise ValueError(
                f"{self.rejected_rows} malformed rows were dropped; the batch "
                "would silently lack them"
            )
        if self.count(value_column, INVALID):
            raise ValueError(f"column {value_column!r} has invalid cells")
        ids = tuple(r.row_id for r in self.rows)
        if len(set(ids)) != len(ids):
            raise ValueError(
                "row identifiers repeat; an observation batch needs unique ids"
            )
        values = tuple(
            None if r.values[i] is None else float(r.values[i]) for r in self.rows
        )
        return ObservationBatch(
            batch_id,
            ids,
            values,
            tuple(spec.unit for _ in ids),
            provenance_ids=tuple(provenance_ids),
        )


@_equation("EQ-MEAS-QC-008")
def _parse_cell(
    text: str | None, spec: ColumnSpec, decimal: str
) -> tuple[Any, str, str]:
    """Parse one cell by its declared column.

    Args:
        text: Cell text, or ``None`` for a cell that is missing whatever the
            declared tokens are (a JSON ``null``).
        spec: Declared column.
        decimal: Decimal mark of the file.

    Returns:
        ``(value, state, reason)``; the reason is empty unless invalid.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    if text is None:
        if spec.missing_policy == "refuse":
            return None, INVALID, "a missing value is not allowed in this column"
        return None, MISSING, ""
    cell = text.strip()
    if cell in spec.missing_tokens:
        if spec.missing_policy == "refuse":
            return None, INVALID, "a missing value is not allowed in this column"
        return None, MISSING, ""
    if spec.dtype == "text":
        return cell, OK, ""
    if spec.dtype == "int":
        if _INT.fullmatch(cell) is None:
            return None, INVALID, "not an integer"
        try:
            return int(cell), OK, ""
        except ValueError:
            return None, INVALID, "integer has too many digits"
    if decimal == "," and "." in cell:
        return None, INVALID, "a point in a file that uses a decimal comma"
    number = cell.replace(",", ".") if decimal == "," else cell
    if _FLOAT.fullmatch(number) is None:
        return None, INVALID, "not a decimal number"
    value = float(number)
    if not math.isfinite(value):
        return None, INVALID, "number out of range"
    if value == 0.0 and re.search("[1-9]", re.split("[eE]", number)[0]):
        return None, INVALID, "a nonzero number underflows to zero"
    return value, OK, ""


@_equation("EQ-MEAS-QC-008")
def _duplicates(
    rows: Sequence[IngestRow],
    columns: Sequence[ColumnSpec],
    names: tuple[str, ...],
) -> list[DuplicateGroup]:
    """Group rows that share the parsed values of some columns.

    Args:
        rows: Parsed rows.
        columns: Declared columns.
        names: Columns that form the key.

    Returns:
        One group per repeated key, in order of first occurrence; rows with
        a missing or invalid key cell are not compared.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    index = [[c.name for c in columns].index(n) for n in names]
    groups: dict[tuple[Any, ...], list[int]] = {}
    for position, row in enumerate(rows):
        if any(row.states[i] != OK for i in index):
            continue
        key = tuple(row.values[i] for i in index)
        groups.setdefault(key, []).append(position)
    return [
        DuplicateGroup(
            names,
            tuple(str(v) for v in key),
            tuple(rows[p].row_id for p in members),
            tuple(rows[p].record for p in members),
        )
        for key, members in groups.items()
        if len(members) > 1
    ]


@dataclass(frozen=True)
class _Record:
    """One record of a text file, before its cells are parsed.

    Attributes:
        record: Position in the file (record number or line number).
        cells: One cell per declared column, or ``None`` for a malformed row.
        problem: Why the row is malformed (used when ``cells`` is ``None``).
        shown: Text of a malformed row, for the report.
        notes: ``(column, text, reason)`` entries that belong to the row but
            to no declared cell, such as a key the manifest does not declare.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """

    record: int
    cells: tuple[Any, ...] | None
    problem: str = ""
    shown: str = ""
    notes: tuple[tuple[str, str, str], ...] = ()


@_equation("EQ-MEAS-OBS-005")
@_equation("EQ-MEAS-QC-008")
def _assemble(
    manifest: DatasetManifest,
    file_path: str,
    file_hash: str,
    records: Iterable[_Record],
    parse: Callable[[Any, ColumnSpec], tuple[Any, str, str]],
    show: Callable[[Any], str],
    *,
    id_column: str,
    key_columns: tuple[str, ...],
    on_invalid: str,
    on_duplicate: str,
    word: str,
) -> IngestTable:
    """Parse the cells of every record and collect identifiers and duplicates.

    This is the part of the reader that does not depend on the text format:
    the format front end only turns bytes into records.

    Args:
        manifest: Manifest that declares the columns.
        file_path: Relative path of the file.
        file_hash: SHA-256 of the bytes that were parsed.
        records: The records in file order.
        parse: Parses one cell by its column: ``(value, state, reason)``.
        show: Text of a cell for the report of an invalid cell.
        id_column: Row identifier column, or empty.
        key_columns: Columns whose combined value must be unique.
        on_invalid: ``"refuse"`` or ``"report"``.
        on_duplicate: ``"report"`` or ``"refuse"``.
        word: Name of a record in messages (``"record"`` or ``"line"``).

    Returns:
        The table.

    Raises:
        ValueError: As :func:`read_dataset_csv`.

    References:
        [EQ-MEAS-QC-008], [EQ-MEAS-OBS-005]. No mathematical equation is
        evaluated.

    """
    names = [c.name for c in manifest.columns]
    id_index = names.index(id_column) if id_column else -1
    rows: list[IngestRow] = []
    invalid: list[InvalidCell] = []
    rejected = 0
    for ordinal, item in enumerate(records, start=1):
        record = item.record
        if item.cells is None:
            if on_invalid == "refuse":
                raise ValueError(f"{word} {record}: {item.problem}")
            invalid.append(InvalidCell(record, "<row>", item.shown, item.problem))
            rejected += 1
            continue
        values: list[Any] = []
        states: list[str] = []
        for cell, spec in zip(item.cells, manifest.columns, strict=True):
            value, state, reason = parse(cell, spec)
            if state == INVALID:
                if on_invalid == "refuse":
                    raise ValueError(f"{word} {record}, column {spec.name!r}: {reason}")
                invalid.append(InvalidCell(record, spec.name, show(cell), reason))
            values.append(value)
            states.append(state)
        for column, text, reason in item.notes:
            if on_invalid == "refuse":
                raise ValueError(f"{word} {record}, column {column!r}: {reason}")
            invalid.append(InvalidCell(record, column, text, reason))
        if id_index >= 0:
            if states[id_index] != OK:
                if on_invalid == "refuse":
                    raise ValueError(f"{word} {record}: the row identifier is missing")
                invalid.append(
                    InvalidCell(
                        record, id_column, show(item.cells[id_index]), "missing row id"
                    )
                )
                row_id = f"row-{ordinal}"
            else:
                row_id = str(values[id_index])
        else:
            row_id = f"row-{ordinal}"
        rows.append(IngestRow(row_id, record, tuple(values), tuple(states)))
    groups: list[DuplicateGroup] = []
    if id_column:
        groups.extend(_duplicates(rows, manifest.columns, (id_column,)))
    if key_columns:
        groups.extend(_duplicates(rows, manifest.columns, key_columns))
    if groups and on_duplicate == "refuse":
        g = groups[0]
        raise ValueError(
            f"repeated {list(g.columns)} {list(g.key)} at records {list(g.records)}"
        )
    return IngestTable(
        manifest.dataset_id,
        manifest.digest(),
        file_path,
        file_hash,
        manifest.columns,
        tuple(rows),
        tuple(invalid),
        rejected,
        tuple(groups),
    )


@_equation("EQ-MEAS-QC-008")
def _check_policies(on_invalid: str, on_duplicate: str) -> None:
    """Refuse an unknown invalid-cell or duplicate policy.

    Args:
        on_invalid: Policy for invalid cells.
        on_duplicate: Policy for repeated identifiers and keys.

    Raises:
        ValueError: If a policy is not one of the allowed texts.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    if on_invalid not in _INVALID_POLICIES:
        raise ValueError(f"on_invalid must be one of {_INVALID_POLICIES}")
    if on_duplicate not in _DUPLICATE_POLICIES:
        raise ValueError(f"on_duplicate must be one of {_DUPLICATE_POLICIES}")


@_equation("EQ-MEAS-QC-008")
def _check_named_columns(manifest: DatasetManifest, needed: Iterable[str]) -> None:
    """Refuse a format that names a column the manifest does not declare.

    Args:
        manifest: The manifest.
        needed: Column names the format uses (identifier and key columns).

    Raises:
        ValueError: If a name is not a declared column.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    names = [c.name for c in manifest.columns]
    for name in needed:
        if name not in names:
            raise ValueError(f"unknown column {name!r} in the format")


@_equation("EQ-MEAS-OBS-005")
@_equation("EQ-MEAS-QC-008")
@_source(
    "REF-NIST-FIPS-180-4",
    where="Section 6.2",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (nvlpubs.nist.gov).",
)
@_scientific_method(
    "uncertis.read_dataset_csv", operation="measurement.data.dataset_ingestion"
)
def read_dataset_csv(
    manifest: DatasetManifest,
    root: str | Path,
    path: str | None = None,
    *,
    format: CsvFormat | None = None,  # noqa: A002
    limits: ResourceLimits | None = None,
    on_invalid: str = "refuse",
    on_duplicate: str = "report",
) -> IngestTable:
    """Read a manifest's CSV file after checking its size and SHA-256.

    The hash is an integrity check of the bytes against the manifest; it
    does not prove who produced them.

    Args:
        manifest: Manifest that declares the file and its columns.
        root: Data directory.
        path: Relative path of the file; may be omitted when the manifest
            lists one file.
        format: Delimiter, decimal mark, units row, id and key columns.
        limits: Resource limits for bytes, rows, columns and field length.
        on_invalid: ``"refuse"`` raises at the first invalid cell or
            malformed row; ``"report"`` keeps the row with a ``None`` value
            and lists the cell in ``invalid`` (a malformed row is dropped
            and counted in ``rejected_rows``).
        on_duplicate: ``"report"`` lists repeated identifiers and keys;
            ``"refuse"`` raises on the first.

    Returns:
        The table; nothing is imputed, converted or sorted. Header and
        units-row cells are compared as written (no stripping); data cells
        are stripped. A nonzero number that underflows to zero, and an
        integer of more than Python's digit limit, are invalid cells.

    Raises:
        ManifestVerificationError: If the file differs from the manifest.
        SchemaDriftError: If the header (or units row) differs from the
            manifest.
        ResourceLimitError: If a resource limit is exceeded.
        ValueError: On a malformed file, an invalid cell or a duplicate when
            the policy says refuse, or an unknown policy or column.

    References:
        [REF-NIST-FIPS-180-4, Section 6.2], [EQ-MEAS-QC-008], [EQ-MEAS-OBS-005]. No
        mathematical equation is evaluated.

    """
    _check_policies(on_invalid, on_duplicate)
    fmt = format or CsvFormat()
    declared = DECLARED_FORMATS.get(manifest.parser)
    if declared == "jsonl" or (declared == "tsv" and fmt.delimiter != "\t"):
        raise DatasetFormatError(
            f"the manifest declares {declared} (parser {manifest.parser!r}); "
            "this reader does not read it"
        )
    bounds = limits or ResourceLimits()
    _check_named_columns(
        manifest, (*fmt.key_columns, *([fmt.id_column] if fmt.id_column else []))
    )
    file_path = path if path is not None else manifest.files[0].path
    raw = manifest.read_verified(root, path, limits=bounds)
    file_hash = next(f.sha256 for f in manifest.files if f.path == file_path)
    text = read_text_limited(raw, bounds).removeprefix(_BOM)
    table_rows = read_csv_rows_limited(text, bounds, delimiter=fmt.delimiter)
    while table_rows and not table_rows[-1]:
        table_rows.pop()
    if not table_rows:
        raise ValueError("the file is empty")
    manifest.check_schema(
        table_rows[0], table_rows[1] if fmt.units_row and len(table_rows) > 1 else None
    )
    if fmt.units_row and len(table_rows) < 2:
        raise ValueError("the file has no units row")
    first = 2 + (1 if fmt.units_row else 0)
    ncols = len(manifest.columns)
    records = (
        _Record(
            first + ordinal - 1,
            tuple(cells) if len(cells) == ncols else None,
            f"{len(cells)} cells, expected {ncols}",
            fmt.delimiter.join(cells),
        )
        for ordinal, cells in enumerate(table_rows[first - 1 :], start=1)
    )
    return _assemble(
        manifest,
        file_path,
        file_hash,
        records,
        lambda cell, spec: _parse_cell(cell, spec, fmt.decimal),
        str,
        id_column=fmt.id_column,
        key_columns=fmt.key_columns,
        on_invalid=on_invalid,
        on_duplicate=on_duplicate,
        word="record",
    )
