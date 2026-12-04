"""One entry point for CSV, tab-separated and JSON Lines files of a manifest.

:func:`read_dataset_table` reads a file of a
:class:`~probstat.measurement.DatasetManifest` with the reader that matches
its text format and returns the same :class:`~probstat.measurement.IngestTable`
for all three:

- comma-separated text, through :func:`~probstat.measurement.read_dataset_csv`
  (unchanged);
- tab-separated text, the same reader with a tab as delimiter
  (:meth:`~probstat.measurement.CsvFormat.tsv`), not a second parser;
- JSON Lines, through :func:`~probstat.measurement.read_dataset_jsonl`.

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

from probstat.measurement.dataset_csv import (
    _BOM,
    CsvFormat,
    IngestTable,
    read_dataset_csv,
)
from probstat.measurement.dataset_jsonl import (
    JsonlFormat,
    jsonl_cell_rows,
    read_dataset_jsonl,
)
from probstat.measurement.dataset_manifest import DatasetManifest
from probstat.measurement.limits import (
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

PARSER_CSV = "probstat.measurement.dataset_csv"
"""Parser name that declares comma-separated (or other delimited) text."""

PARSER_TSV = "probstat.measurement.dataset_tsv"
"""Parser name that declares tab-separated text."""

PARSER_JSONL = "probstat.measurement.dataset_jsonl"
"""Parser name that declares JSON Lines."""

_DECLARED = {PARSER_CSV: "csv", PARSER_TSV: "tsv", PARSER_JSONL: "jsonl"}
_CSV_KEYS = ("delimiter", "decimal", "units_row", "id_column", "key_columns")
_JSONL_KEYS = ("kind", "units_line", "id_column", "key_columns")


class DatasetFormatError(ValueError):
    """The text format of a read does not match the one the manifest declares.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """


def format_kind(fmt: CsvFormat | JsonlFormat) -> str:
    """Return ``"csv"``, ``"tsv"`` or ``"jsonl"`` for a format.

    Args:
        fmt: A text format. A :class:`~probstat.measurement.CsvFormat` with a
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


def text_format_from_dict(data: Mapping[str, Any]) -> CsvFormat | JsonlFormat:
    """Rebuild a format from its ``as_dict`` data.

    Args:
        data: The dictionary of a :class:`~probstat.measurement.CsvFormat`
            (no ``kind`` key) or of a :class:`~probstat.measurement.JsonlFormat`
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


def _parser_of(kind: str) -> str:
    """Return the parser name that declares a kind.

    Args:
        kind: ``"csv"``, ``"tsv"`` or ``"jsonl"``.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    return next(name for name, k in _DECLARED.items() if k == kind)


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


def indication_csv_text(
    raw: bytes,
    manifest: DatasetManifest,
    fmt: CsvFormat | JsonlFormat,
    *,
    limits: ResourceLimits | None = None,
) -> str:
    """Return a file as comma-separated text with a header and Unix newlines.

    This is the adapter for readers that only know comma text (the campaign
    indication reader). Comma-separated input is decoded and returned
    unchanged. Tab-separated input is split by the CSV parser and written
    again with commas (quoted where a cell needs it). JSON Lines is turned
    into rows by :func:`~probstat.measurement.jsonl_cell_rows` under a header
    of the manifest's column names. The result is a function of the bytes,
    the manifest and the format only, so it is the same at ingestion and when
    a stored record is replayed.

    Args:
        raw: The bytes of the file.
        manifest: The manifest that declares the columns.
        fmt: The text format of the file.
        limits: Resource limits.

    Returns:
        The comma-separated text.

    Raises:
        ValueError: If the bytes are not UTF-8, a line is malformed or the
            file is empty.
        ResourceLimitError: If a limit is exceeded.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    bounds = limits or ResourceLimits()
    kind = format_kind(fmt)
    if kind == "csv":
        return raw.decode("utf-8")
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
