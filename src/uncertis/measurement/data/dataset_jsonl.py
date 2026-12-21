"""Offline JSON Lines reader that checks a file against its dataset manifest.

:func:`read_dataset_jsonl` is the JSON Lines counterpart of
:func:`~uncertis.measurement.read_dataset_csv`. One JSON object per line is
one row. It reuses the manifest check of the raw bytes (size and SHA-256 on
the very bytes that are parsed), the cell rules of the CSV reader (missing
tokens, integer and decimal ranges, stripped text), the identifier and
duplicate handling and the :class:`~uncertis.measurement.IngestTable`, so a
table read from JSON Lines is the table the CSV route gives for the same
values.

What JSON Lines adds is a type of its own, and the reader checks it: a
``float`` column needs a JSON number, an ``int`` column a JSON integer
literal (no point, no exponent), a ``text`` column a JSON string, and
``null`` is a missing value. A JSON string in a numeric column is a type
mismatch unless it is one of the column's missing-value tokens. ``true``,
``false``, arrays and objects are never accepted. Numbers are read from their
literal text, so no value passes through a rounding step before the range
rules apply: ``NaN``, ``Infinity`` and ``-Infinity`` are refused by the JSON
parser, and a literal that overflows (for example ``1e999``) is an invalid
cell, as in the CSV route. A repeated key in one object is refused, and a
line that is not valid JSON or not an object is refused with its line number
whatever the invalid-cell policy is (as a CSV file that does not parse is).

The format has no header. Every declared column must be present in every
object (use ``null`` for a missing value); an object with absent keys is a
malformed row, handled like a CSV row with too few cells. A key that the
manifest does not declare is refused under ``on_invalid="refuse"`` and,
under ``"report"``, listed in ``invalid`` with its line number while the row
is kept without it. An optional units line (see :class:`JsonlFormat`) is
compared with the manifest like the CSV units row. A leading byte order mark
is removed after the hash is checked, as in the CSV route. Only the standard
library is used and nothing is fetched. The manifest must declare JSON Lines
in its ``parser`` field (:data:`~uncertis.measurement.PARSER_JSONL`); a
manifest that declares anything else is refused with
:class:`~uncertis.measurement.DatasetFormatError`. Lines end at a line feed,
a carriage return (with or without a line feed), a vertical tab, a form feed
or U+001C to U+001E, none of which JSON allows unescaped in a string;
U+0085, U+2028 and U+2029 may stand inside a string and do not end a line.
Records are numbered by physical line; blank lines are skipped and counted in
the numbering.

Experimental (unreleased; ADR-0381).

References:
    [REF-NIST-FIPS-180-4], [REF-JCGM-200-2012]. Equations
    [EQ-MEAS-OBS-005], [EQ-MEAS-QC-008].

"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.measurement.data.dataset_csv import (
    _BOM,
    _INT,
    DECLARED_FORMATS,
    PARSER_JSONL,
    DatasetFormatError,
    IngestTable,
    _assemble,
    _check_named_columns,
    _check_policies,
    _parse_cell,
    _Record,
)
from uncertis.measurement.data.dataset_manifest import ColumnSpec, DatasetManifest
from uncertis.measurement.data.limits import (
    JsonNumberText,
    ResourceLimitError,
    ResourceLimits,
    load_json_limited,
    read_text_limited,
)
from uncertis.measurement.data.limits import (
    _lines as _numbered_lines,
)

__all__ = [
    "JsonlFormat",
    "jsonl_cell_rows",
    "read_dataset_jsonl",
]


@dataclass(frozen=True)
class JsonlFormat:
    """Explicit format of a JSON Lines file.

    Attributes:
        units_line: Whether the first non-blank line is an object that maps
            every declared column name to its unit symbol (text), compared
            with the manifest like the units row of a CSV file. JSON Lines
            has no unit convention of its own; this one is the library's.
        id_column: Column that holds the row identifier, or empty to number
            rows ``row-1``, ``row-2``, ... in file order.
        key_columns: Columns whose combined value must be unique; repeats
            are reported as duplicates.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """

    units_line: bool = False
    id_column: str = ""
    key_columns: tuple[str, ...] = ()

    @_equation("EQ-MEAS-QC-008")
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If ``units_line`` is not a bool or a column name is
                not text.

        References:
            [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

        """
        if not isinstance(self.units_line, bool):
            raise ValueError("units_line must be True or False")
        if isinstance(self.key_columns, str):
            raise ValueError("key_columns must be a tuple of names, not one text")
        keys = tuple(self.key_columns)
        if not isinstance(self.id_column, str) or not all(
            isinstance(k, str) for k in keys
        ):
            raise ValueError("column names must be text")
        object.__setattr__(self, "key_columns", keys)

    @_equation("EQ-MEAS-QC-008")
    def as_dict(self) -> dict[str, Any]:
        """Return the format as plain data, for example for a cache key.

        The ``kind`` entry tells it from the dictionary of a
        :class:`~uncertis.measurement.CsvFormat`.

        References:
            [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

        """
        return {
            "kind": "jsonl",
            "units_line": self.units_line,
            "id_column": self.id_column,
            "key_columns": list(self.key_columns),
        }


class _Cell(NamedTuple):
    """One JSON value as a cell: its kind and its text.

    Attributes:
        kind: ``"null"``, ``"number"``, ``"string"`` or the JSON type name
            of a value that is never accepted (``"boolean"``, ``"array"``,
            ``"object"``).
        text: ``""`` for null, the literal for a number, the string itself
            for a string, a short JSON text otherwise.

    """

    kind: str
    text: str


@_equation("EQ-MEAS-QC-008")
def _printable(text: str) -> str:
    """Return text that encodes to UTF-8, escaping it when it does not.

    A JSON escape for an unpaired surrogate makes a string that no UTF-8 encoder
    accepts. Text that goes into a report of invalid cells is kept as the
    ASCII-escaped JSON text in that case.

    Args:
        text: Text from a parsed JSON value or key.

    Returns:
        ``text`` itself if it encodes, else its JSON text (quoted, ASCII).

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return json.dumps(text, ensure_ascii=True)
    return text


@_equation("EQ-MEAS-QC-008")
def _cell_of(value: Any) -> _Cell:
    """Classify one parsed JSON value.

    Args:
        value: A value from :func:`~uncertis.measurement.load_json_limited`
            with ``numbers_as_text=True``.

    Returns:
        The cell.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    if value is None:
        return _Cell("null", "")
    if isinstance(value, JsonNumberText):
        return _Cell("number", str(value))
    if isinstance(value, str):
        return _Cell("string", value)
    kind = (
        "boolean"
        if isinstance(value, bool)
        else "array"
        if isinstance(value, list)
        else "object"
    )
    return _Cell(kind, _json_text(value)[:100])


@_equation("EQ-MEAS-QC-008")
def _json_text(value: Any) -> str:
    """Write a parsed value as JSON text, numbers as their literals.

    Args:
        value: A value parsed with ``numbers_as_text=True``.

    Returns:
        Compact JSON text, for messages only.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    if isinstance(value, JsonNumberText):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=True)
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, list):
        return "[" + ",".join(_json_text(v) for v in value) + "]"
    return (
        "{"
        + ",".join(
            f"{json.dumps(k, ensure_ascii=True)}:{_json_text(v)}"
            for k, v in value.items()
        )
        + "}"
    )


@_equation("EQ-MEAS-QC-008")
def _parse_json_cell(cell: _Cell, spec: ColumnSpec) -> tuple[Any, str, str]:
    """Check the JSON type of a cell against its column, then parse it.

    Args:
        cell: The cell.
        spec: Declared column.

    Returns:
        ``(value, state, reason)`` as :func:`_parse_cell`; the reason names
        the mismatch between the JSON type and the declared type.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    if cell.kind == "null":
        return _parse_cell(None, spec, ".")
    if cell.kind not in ("number", "string"):
        return None, "invalid", f"a JSON {cell.kind} where {spec.dtype} is declared"
    if cell.kind == "number":
        if spec.dtype == "text":
            return None, "invalid", "a JSON number where text is declared"
        if spec.dtype == "int" and _INT.fullmatch(cell.text) is None:
            return None, "invalid", "a JSON number with a point or exponent for int"
        return _parse_cell(cell.text, spec, ".")
    try:
        cell.text.encode("utf-8")
    except UnicodeEncodeError:
        return None, "invalid", "a string with an unpaired surrogate"
    if spec.dtype != "text" and cell.text.strip() not in spec.missing_tokens:
        return None, "invalid", f"a JSON string where {spec.dtype} is declared"
    return _parse_cell(cell.text, spec, ".")


@_equation("EQ-MEAS-QC-008")
def _lines(text: str, limits: ResourceLimits) -> Iterator[tuple[int, str]]:
    """Yield the numbered non-blank lines, bounded by ``max_rows``.

    The split is that of :func:`~uncertis.measurement.load_jsonl_limited`:
    line feed, carriage return, vertical tab, form feed and U+001C to U+001E,
    never U+0085, U+2028 or U+2029, which are legal inside a JSON string.

    Args:
        text: File text.
        limits: Resource limits; ``max_rows`` bounds the number of lines.

    Yields:
        ``(line number, line)``, numbering from 1.

    Raises:
        ResourceLimitError: If there are more lines than ``max_rows``.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    count = 0
    for number, line in _numbered_lines(text):
        count += 1
        if count > limits.max_rows:
            raise ResourceLimitError(f"more than {limits.max_rows} lines")
        yield number, line


@_equation("EQ-MEAS-QC-008")
def _load_object(line: str, number: int, limits: ResourceLimits) -> dict[str, Any]:
    """Parse one line as a JSON object under the limits.

    Args:
        line: The line.
        number: Its line number.
        limits: Resource limits.

    Returns:
        The object, with numbers as :class:`JsonNumberText`.

    Raises:
        ResourceLimitError: If a limit is exceeded; the message has the line.
        ValueError: If the line is not valid JSON, has a repeated key or a
            ``NaN`` or ``Infinity`` constant, or is not an object.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    try:
        value = load_json_limited(line, limits, numbers_as_text=True)
    except ResourceLimitError as error:
        raise ResourceLimitError(f"line {number}: {error}") from None
    except ValueError as error:
        raise ValueError(f"line {number}: {error}") from None
    if not isinstance(value, dict):
        raise ValueError(f"line {number}: a JSON object is required per line")
    return value


@_equation("EQ-MEAS-OBS-005")
def _check_units_line(
    manifest: DatasetManifest, obj: dict[str, Any], number: int
) -> None:
    """Compare a units line with the manifest.

    Args:
        manifest: The manifest.
        obj: The parsed units line.
        number: Its line number.

    Raises:
        SchemaDriftError: If the keys or a unit differ from the manifest.
        ValueError: If a unit is not text.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    names = [c.name for c in manifest.columns]
    if set(obj) != set(names):
        manifest.check_schema(list(obj), None)
    units = [obj[name] for name in names]
    if not all(isinstance(u, str) and not isinstance(u, JsonNumberText) for u in units):
        raise ValueError(f"line {number}: every unit must be a JSON string")
    manifest.check_schema(names, units)


@_equation("EQ-MEAS-OBS-005")
@_equation("EQ-MEAS-QC-008")
def _records(
    text: str,
    manifest: DatasetManifest,
    fmt: JsonlFormat,
    limits: ResourceLimits,
) -> list[_Record]:
    """Turn the text into records of cells, after the units line.

    Args:
        text: File text without a byte order mark.
        manifest: The manifest.
        fmt: The format.
        limits: Resource limits.

    Returns:
        One record per data line, in file order.

    Raises:
        ValueError: If a line is malformed, the file is empty or the units
            line is absent.
        SchemaDriftError: If the units line differs from the manifest.
        ResourceLimitError: If a limit is exceeded.

    References:
        [EQ-MEAS-QC-008], [EQ-MEAS-OBS-005]. No mathematical equation is
        evaluated.

    """
    names = [c.name for c in manifest.columns]
    declared = set(names)
    lines = list(_lines(text, limits))
    if not lines:
        raise ValueError("the file is empty")
    if fmt.units_line:
        number, line = lines.pop(0)
        _check_units_line(manifest, _load_object(line, number, limits), number)
    out: list[_Record] = []
    for number, line in lines:
        obj = _load_object(line, number, limits)
        missing = [n for n in names if n not in obj]
        extra = sorted(set(obj) - declared)
        if missing:
            out.append(
                _Record(
                    number,
                    None,
                    f"keys differ: missing {missing}, unexpected {extra}",
                    line,
                )
            )
            continue
        notes = tuple(
            (
                _printable(k),
                _printable(_cell_of(obj[k]).text),
                "a key the manifest does not declare",
            )
            for k in extra
        )
        out.append(_Record(number, tuple(_cell_of(obj[n]) for n in names), notes=notes))
    return out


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
    "uncertis.read_dataset_jsonl", operation="measurement.data.dataset_ingestion"
)
def read_dataset_jsonl(
    manifest: DatasetManifest,
    root: str | Path,
    path: str | None = None,
    *,
    format: JsonlFormat | None = None,  # noqa: A002
    limits: ResourceLimits | None = None,
    on_invalid: str = "refuse",
    on_duplicate: str = "report",
) -> IngestTable:
    """Read a manifest's JSON Lines file after checking its size and SHA-256.

    The hash is an integrity check of the bytes against the manifest; it
    does not prove who produced them.

    Args:
        manifest: Manifest that declares the file and its columns.
        root: Data directory.
        path: Relative path of the file; may be omitted when the manifest
            lists one file.
        format: Units line, id and key columns.
        limits: Resource limits for bytes, lines, keys and field length.
        on_invalid: ``"refuse"`` raises at the first invalid cell, absent
            key or undeclared key; ``"report"`` keeps the row with a ``None``
            value and lists the cell in ``invalid`` (a row with absent keys
            is dropped and counted in ``rejected_rows``; an undeclared key
            is listed and the row is kept).
        on_duplicate: ``"report"`` lists repeated identifiers and keys;
            ``"refuse"`` raises on the first.

    Returns:
        The table; nothing is imputed, converted or sorted. ``record`` is the
        physical line number. Data cells are stripped as in the CSV route. A
        nonzero number that underflows to zero, and an integer of more than
        Python's digit limit, are invalid cells.

    Raises:
        ManifestVerificationError: If the file differs from the manifest.
        SchemaDriftError: If the units line differs from the manifest.
        ResourceLimitError: If a resource limit is exceeded.
        ValueError: On a line that is not a JSON object (named by line
            number), an invalid cell or a duplicate when the policy says
            refuse, or an unknown policy or column.

    References:
        [REF-NIST-FIPS-180-4, Section 6.2], [EQ-MEAS-QC-008], [EQ-MEAS-OBS-005]. No
        mathematical equation is evaluated.

    """
    _check_policies(on_invalid, on_duplicate)
    if DECLARED_FORMATS.get(manifest.parser) != "jsonl":
        raise DatasetFormatError(
            f"the manifest does not declare jsonl: its parser is "
            f"{manifest.parser!r}, expected {PARSER_JSONL!r}"
        )
    fmt = format or JsonlFormat()
    bounds = limits or ResourceLimits()
    _check_named_columns(
        manifest, (*fmt.key_columns, *([fmt.id_column] if fmt.id_column else []))
    )
    file_path = path if path is not None else manifest.files[0].path
    raw = manifest.read_verified(root, path, limits=bounds)
    file_hash = next(f.sha256 for f in manifest.files if f.path == file_path)
    text = read_text_limited(raw, bounds).removeprefix(_BOM)
    return _assemble(
        manifest,
        file_path,
        file_hash,
        _records(text, manifest, fmt, bounds),
        _parse_json_cell,
        lambda cell: _printable(cell.text),
        id_column=fmt.id_column,
        key_columns=fmt.key_columns,
        on_invalid=on_invalid,
        on_duplicate=on_duplicate,
        word="line",
    )


@_equation("EQ-MEAS-QC-008")
def jsonl_cell_rows(
    text: str,
    manifest: DatasetManifest,
    format: JsonlFormat | None = None,  # noqa: A002
    *,
    limits: ResourceLimits | None = None,
) -> list[list[str]]:
    """Return the data lines of JSON Lines text as rows of cell text.

    The columns are those of the manifest, in the manifest's order (the keys
    of a JSON object have no order); ``null`` becomes the empty text, a number
    its literal and a string itself. Nothing is parsed against the declared
    types: use :func:`read_dataset_jsonl` for that. The campaign route uses
    this to hand the cells to the indication reader that reads comma text.

    Args:
        text: The file text (a leading byte order mark is removed).
        manifest: The manifest that declares the columns.
        format: The format; the units line is skipped if declared.
        limits: Resource limits.

    Returns:
        One list of cell texts per data line.

    Raises:
        ValueError: If a line is malformed or lacks a declared key.
        SchemaDriftError: If the units line differs from the manifest.
        ResourceLimitError: If a limit is exceeded.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    records = _records(
        text.removeprefix(_BOM),
        manifest,
        format or JsonlFormat(),
        limits or ResourceLimits(),
    )
    rows: list[list[str]] = []
    for item in records:
        if item.cells is None:
            raise ValueError(f"line {item.record}: {item.problem}")
        rows.append([cell.text for cell in item.cells])
    return rows
