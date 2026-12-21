"""One entry point for CSV, tab-separated and JSON Lines files of a manifest.

:func:`read_dataset_table` reads a file of a
:class:`~uncertis.measurement.DatasetManifest` with the reader that matches
its text format and returns the same :class:`~uncertis.measurement.IngestTable`
for all three:

- comma-separated text, through :func:`~uncertis.measurement.read_dataset_csv`
  (unchanged);
- tab-separated text, the same reader with a tab as delimiter
  (:meth:`~uncertis.measurement.CsvFormat.tsv`), not a second parser;
- JSON Lines, through :func:`~uncertis.measurement.read_dataset_jsonl`.

The format is declared in the manifest, in its ``parser`` field, which is
part of the manifest digest and of every derived-cache key:
:data:`PARSER_TSV` and :data:`PARSER_JSONL` declare the two new formats.
A manifest whose parser is any other text is read as comma-separated text,
exactly as before this module existed. A format that the manifest does not
declare is refused (:class:`DatasetFormatError`): a tab or JSON Lines reader
on a manifest that declares something else, and a comma reader on a manifest
that declares tabs or JSON Lines. The digest of the raw file differs between
formats even when the table is the same, so the derived-cache key differs
too; the table digests (:meth:`IngestTable.content_digest` and
:meth:`IngestTable.order_free_digest`) are equal.

Experimental (unreleased; ADR-0381).

References:
    [REF-NIST-FIPS-180-4]. Equations [EQ-MEAS-OBS-005], [EQ-MEAS-QC-008].

"""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.measurement.data.dataset_csv import (
    _BOM,
    DECLARED_FORMATS,
    PARSER_CSV,
    PARSER_JSONL,
    PARSER_TSV,
    CsvFormat,
    DatasetFormatError,
    IngestTable,
    read_dataset_csv,
)
from uncertis.measurement.data.dataset_jsonl import (
    JsonlFormat,
    jsonl_cell_rows,
    read_dataset_jsonl,
)
from uncertis.measurement.data.dataset_manifest import DatasetManifest
from uncertis.measurement.data.limits import (
    ResourceLimits,
    read_csv_rows_limited,
    read_text_limited,
)

__all__ = [
    "PARSER_CSV",
    "PARSER_JSONL",
    "PARSER_TSV",
    "DatasetFormatError",
    "declared_text_format",
    "format_kind",
    "indication_csv_text",
    "read_dataset_table",
    "text_format_from_dict",
]

_DECLARED = DECLARED_FORMATS
_CSV_KEYS = ("delimiter", "decimal", "units_row", "id_column", "key_columns")
_JSONL_KEYS = ("kind", "units_line", "id_column", "key_columns")


@_equation("EQ-MEAS-QC-008")
@_scientific_method(
    "uncertis.format_kind", operation="measurement.data.text_format_identification"
)
def format_kind(fmt: CsvFormat | JsonlFormat) -> str:
    """Return ``"csv"``, ``"tsv"`` or ``"jsonl"`` for a format.

    Args:
        fmt: A text format. A :class:`~uncertis.measurement.CsvFormat` with a
            tab as delimiter is ``"tsv"``, any other delimiter ``"csv"``.

    Raises:
        TypeError: If ``fmt`` is neither format class.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    if isinstance(fmt, JsonlFormat):
        return "jsonl"
    if isinstance(fmt, CsvFormat):
        return "tsv" if fmt.delimiter == "\t" else "csv"
    raise TypeError("a CsvFormat or a JsonlFormat is required")


@_equation("EQ-MEAS-OBS-005")
@_scientific_method(
    "uncertis.declared_text_format",
    operation="measurement.data.text_format_identification",
)
def declared_text_format(manifest: DatasetManifest) -> str | None:
    """Return the text format a manifest declares in its parser field.

    Args:
        manifest: The manifest.

    Returns:
        ``"csv"``, ``"tsv"`` or ``"jsonl"`` if the parser is
        :data:`PARSER_CSV`, :data:`PARSER_TSV` or :data:`PARSER_JSONL`, else
        ``None`` (an undeclared parser reads as comma-separated text).

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    return _DECLARED.get(manifest.parser)


@_equation("EQ-MEAS-QC-008")
@_scientific_method(
    "uncertis.text_format_from_dict", operation="measurement.data.text_format_record"
)
def text_format_from_dict(data: Mapping[str, Any]) -> CsvFormat | JsonlFormat:
    """Rebuild a format from its ``as_dict`` data.

    Args:
        data: The dictionary of a :class:`~uncertis.measurement.CsvFormat`
            (no ``kind`` key) or of a :class:`~uncertis.measurement.JsonlFormat`
            (``kind`` equal to ``"jsonl"``), with exactly their keys.

    Returns:
        The format.

    Raises:
        ValueError: If the keys are not those of either format.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    if set(data) == set(_JSONL_KEYS) and data["kind"] == "jsonl":
        return JsonlFormat(
            units_line=data["units_line"],
            id_column=data["id_column"],
            key_columns=tuple(data["key_columns"]),
        )
    if set(data) == set(_CSV_KEYS):
        return CsvFormat(
            delimiter=data["delimiter"],
            decimal=data["decimal"],
            units_row=data["units_row"],
            id_column=data["id_column"],
            key_columns=tuple(data["key_columns"]),
        )
    raise ValueError("a text format record has the keys of neither format")


@_equation("EQ-MEAS-QC-008")
def _default_format(kind: str | None) -> CsvFormat | JsonlFormat:
    """Return the default format of a declared kind.

    Args:
        kind: ``"tsv"``, ``"jsonl"`` or anything else for comma text.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    if kind == "tsv":
        return CsvFormat.tsv()
    if kind == "jsonl":
        return JsonlFormat()
    return CsvFormat()


@_equation("EQ-MEAS-OBS-005")
def _check_declared(manifest: DatasetManifest, fmt: CsvFormat | JsonlFormat) -> None:
    """Refuse a format that the manifest does not declare.

    Args:
        manifest: The manifest.
        fmt: The format to read with.

    Raises:
        DatasetFormatError: If the format is tab-separated or JSON Lines and
            the manifest does not declare it, or the format is comma
            separated and the manifest declares another one.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    kind = format_kind(fmt)
    declared = declared_text_format(manifest)
    if kind == "csv":
        if declared in ("tsv", "jsonl"):
            raise DatasetFormatError(
                f"the manifest declares {declared} (parser {manifest.parser!r}); "
                "it cannot be read as comma-separated text"
            )
    elif declared != kind:
        raise DatasetFormatError(
            f"the manifest does not declare {kind}: its parser is "
            f"{manifest.parser!r}, expected {_parser_of(kind)!r}"
        )


@_equation("EQ-MEAS-OBS-005")
def _parser_of(kind: str) -> str:
    """Return the parser name that declares a kind.

    Args:
        kind: ``"csv"``, ``"tsv"`` or ``"jsonl"``.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    return next(name for name, k in _DECLARED.items() if k == kind)


@_equation("EQ-MEAS-OBS-005")
@_equation("EQ-MEAS-QC-008")
@_source("REF-NIST-FIPS-180-4", where=None, relation="background")
@_scientific_method(
    "uncertis.read_dataset_table", operation="measurement.data.dataset_ingestion"
)
def read_dataset_table(
    manifest: DatasetManifest,
    root: str | Path,
    path: str | None = None,
    *,
    format: CsvFormat | JsonlFormat | None = None,  # noqa: A002
    limits: ResourceLimits | None = None,
    on_invalid: str = "refuse",
    on_duplicate: str = "report",
) -> IngestTable:
    """Read a manifest's file with the reader of its declared text format.

    Args:
        manifest: Manifest that declares the file, its columns and, through
            its ``parser``, the text format.
        root: Data directory.
        path: Relative path of the file; may be omitted when the manifest
            lists one file.
        format: The format to read with; by default the one the manifest
            declares (comma-separated text if it declares none).
        limits: Resource limits.
        on_invalid: ``"refuse"`` or ``"report"``, as for the readers.
        on_duplicate: ``"report"`` or ``"refuse"``, as for the readers.

    Returns:
        The table, with the same fields whatever the format.

    Raises:
        DatasetFormatError: If the format is not the one the manifest
            declares (see the module text).
        ManifestVerificationError: If the file differs from the manifest.
        SchemaDriftError: If the header or units differ from the manifest.
        ResourceLimitError: If a resource limit is exceeded.
        ValueError: As for the readers.
        TypeError: If ``format`` is neither format class.

    References:
        [REF-NIST-FIPS-180-4], [EQ-MEAS-OBS-005], [EQ-MEAS-QC-008]. No
        mathematical equation is evaluated.

    """
    fmt = _default_format(declared_text_format(manifest)) if format is None else format
    _check_declared(manifest, fmt)
    if isinstance(fmt, JsonlFormat):
        return read_dataset_jsonl(
            manifest,
            root,
            path,
            format=fmt,
            limits=limits,
            on_invalid=on_invalid,
            on_duplicate=on_duplicate,
        )
    return read_dataset_csv(
        manifest,
        root,
        path,
        format=fmt,
        limits=limits,
        on_invalid=on_invalid,
        on_duplicate=on_duplicate,
    )


@_equation("EQ-MEAS-QC-008")
@_scientific_method(
    "uncertis.indication_csv_text", operation="measurement.data.comma_text_conversion"
)
def indication_csv_text(
    raw: bytes,
    manifest: DatasetManifest,
    fmt: CsvFormat | JsonlFormat,
    *,
    limits: ResourceLimits | None = None,
) -> str:
    """Return a file as comma text: header, rows, line feeds, no BOM, no units row.

    This is the adapter for readers that only know comma text (the campaign
    indication reader). Delimited input of any delimiter (comma, tab,
    semicolon) is split by the CSV parser, a byte order mark and a units row
    are dropped, and the rows are written again with commas and line feeds
    (quoted where a cell needs it). JSON Lines is turned into rows by
    :func:`~uncertis.measurement.jsonl_cell_rows` under a header of the
    manifest's column names. A decimal comma is refused, because the cells
    would be ambiguous in comma text. The result is a function of the bytes,
    the manifest and the format only, so it is the same at ingestion and when
    a stored record is replayed. The campaign uses it only for tab-separated
    text and JSON Lines and parses comma files as received.

    Args:
        raw: The bytes of the file.
        manifest: The manifest that declares the columns.
        fmt: The text format of the file.
        limits: Resource limits.

    Returns:
        The comma-separated text.

    Raises:
        ValueError: If the bytes are not UTF-8, a line is malformed, the file
            is empty or the format has a decimal comma.
        ResourceLimitError: If a limit is exceeded.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    bounds = limits or ResourceLimits()
    if isinstance(fmt, CsvFormat) and fmt.decimal != ".":
        raise ValueError("a decimal comma cannot be written as comma text")
    text = read_text_limited(raw, bounds).removeprefix(_BOM)
    if isinstance(fmt, JsonlFormat):
        rows = [
            [c.name for c in manifest.columns],
            *jsonl_cell_rows(text, manifest, fmt, limits=bounds),
        ]
    else:
        rows = read_csv_rows_limited(text, bounds, delimiter=fmt.delimiter)
        while rows and not rows[-1]:
            rows.pop()
        if not rows:
            raise ValueError("the file is empty")
        if fmt.units_row and len(rows) > 1:
            del rows[1]
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows(rows)
    return out.getvalue()
