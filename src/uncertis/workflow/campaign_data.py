"""Manifest-checked campaign data and the campaign data report.

:meth:`~uncertis.workflow.ExperimentCampaign.ingest_manifest` takes a
:class:`~uncertis.measurement.DatasetManifest` and a data directory instead of
raw CSV text. The helpers here do the checks that come before the campaign
event: the label must be one of the four registered labels, the manifest
must verify against the files (size and SHA-256), the file is read once with
:meth:`~uncertis.measurement.DatasetManifest.read_verified` and again through
:func:`~uncertis.measurement.read_dataset_csv`, so a file that changed after
the first check is refused at read time, the declared columns and units must
fit the campaign, and every declared split is checked again (disjoint parts,
every unit of the data inside the declaration). The result is the raw text
for the unchanged indication reader and a plain record of the dataset that
the campaign stores in its ``ingest`` event: manifest, digest, label, file
hash, transformation steps, split row counts and the derived-cache key.

:func:`campaign_data_report` builds a JSON-safe document from the campaign
record alone and :func:`campaign_data_report_markdown` renders a short
Markdown text from it. The report lists the provenance of every ingested
dataset, its label, the split declarations, the derived-cache keys and the
analysis steps. It is a record of what was done. It is not a validation: it
does not show that a result is correct, that a source is authentic (a hash
is an integrity check, not authenticity) or that data are fit for a purpose.
A report never calls simulated or analytic-benchmark data real data, and
``claim="real_data"`` raises :class:`DataClaimError` unless every ingested
batch carries the label ``real_data``.

The file may be comma-separated, tab-separated or JSON Lines text; the
manifest declares which in its ``parser`` field (see
:func:`~uncertis.measurement.read_dataset_table`, ADR-0381). All three go
through the same checks, the same table reader and the same record. The raw
text is stored as received. For tab-separated text and JSON Lines the
indication reader, which reads comma text, is handed the same cells written
as comma text by :func:`~uncertis.measurement.indication_csv_text`, a
function of the stored bytes and the manifest, so it gives the same result
when a record is replayed.

Not covered: file formats other than comma-separated, tab-separated and JSON
Lines text with a decimal point and no units row or units line, compressed
files, binary formats, downloads, unit conversion and time-scale conversion.

Experimental (unreleased; ADR-0372, ADR-0381).

References:
    [REF-NIST-FIPS-180-4], [REF-W3C-PROV-2013], [REF-UNCERTIS-REPORTING].
    Equations [EQ-MEAS-OBS-005], [EQ-MEAS-OBS-006].

"""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.evidence_records import canonical_json
from uncertis.measurement import (
    DATASET_LABELS,
    CsvFormat,
    DatasetFormatError,
    DatasetManifest,
    IngestTable,
    JsonlFormat,
    ResourceLimitError,
    ResourceLimits,
    SplitDeclaration,
    assign_rows,
    declared_text_format,
    derived_cache_key,
    format_kind,
    indication_csv_text,
    read_dataset_table,
    text_format_from_dict,
    verify_split_plan,
)
from uncertis.measurement.data.records import REQUIRED_COLUMNS

__all__ = [
    "CAMPAIGN_DATA_REPORT_SCHEMA",
    "DataClaimError",
    "ManifestIngestError",
    "campaign_data_report",
    "campaign_data_report_json",
    "campaign_data_report_markdown",
]

TextFormat = CsvFormat | JsonlFormat
"""The text formats a manifest-checked campaign file may have."""

# a file-format identifier, kept from before the rename (ADR-0451)
CAMPAIGN_DATA_REPORT_SCHEMA = "uncertis.campaign_data_report/1"
"""Schema identifier written to every campaign data report."""

REPORT_STATEMENT = (
    "This report records which data a campaign ingested and which steps were "
    "recorded. It is a record of what was done, not a validation: it does not "
    "show that a result is correct, that a source is authentic or that the "
    "data are fit for a purpose."
)
"""Sentence that opens every report; it states what the report is."""

_LABEL_TEXT = {
    "real_data": "real data",
    "reference_product": "reference product (a derived product, not independent "
    "ground truth)",
    "simulated": "simulated data",
    "analytic_benchmark": "analytic benchmark",
}
_UNLABELLED = "unlabelled"
_NOT_COVERED = (
    "file formats other than comma-separated, tab-separated and JSON Lines text "
    "with a decimal point and no units row or units line",
    "compressed or archive files and downloads",
    "unit conversion and time-scale conversion",
    "authenticity of the source: a hash is an integrity check only",
    "a validation of any result",
)
_CLAIMS = ("as_recorded", "real_data")


class ManifestIngestError(ValueError):
    """A manifest, its files or its splits were refused before ingestion.

    The message starts with the check that failed (``label``, ``verification``,
    ``read``, ``schema``, ``units``, ``split``, ``format``).

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """


class DataClaimError(ValueError):
    """A report was asked to describe data as real data that are not.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """


@dataclass(frozen=True)
class PreparedBatch:
    """Raw text and dataset record of one manifest-checked batch.

    Attributes:
        raw_csv: The decoded bytes that were hashed and parsed (comma,
            tab-separated or JSON Lines text, as received).
        dataset: Plain record stored under ``dataset`` in the ingest event.
        indication_text: The same cells as comma text for the indication
            reader; equal to ``raw_csv`` for comma-separated text.

    References:
        [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

    """

    raw_csv: str
    dataset: dict[str, Any]
    indication_text: str


@_source(
    "REF-UNCERTIS-REPORTING",
    where="docs/references.md#ref-uncertis-reporting",
    relation="background",
)
def _describe(error: Exception) -> str:
    """Return a message for a reading error that holds no local path.

    An operating-system error carries the absolute file name in its text, and
    that text would enter the hash-chained campaign record, so only its type
    is kept. Other errors name files by their published relative path.

    Args:
        error: The exception caught while verifying or reading.

    Returns:
        The exception type for an ``OSError``, otherwise its message.

    References:
        [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

    """
    if isinstance(error, OSError):
        return f"{type(error).__name__} while accessing the raw files"
    return str(error)


@_equation("EQ-MEAS-OBS-005")
def _check_label(manifest: object) -> str:
    """Return the label of a manifest, refusing a missing or unknown one.

    Args:
        manifest: Object that should be a :class:`DatasetManifest`.

    Returns:
        The label.

    Raises:
        ManifestIngestError: If the object is not a manifest or its label is
            missing or not one of :data:`DATASET_LABELS`.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    if not isinstance(manifest, DatasetManifest):
        raise ManifestIngestError("format: a DatasetManifest is required")
    label = manifest.label
    if not isinstance(label, str) or label not in DATASET_LABELS:
        raise ManifestIngestError(
            f"label: the dataset label is missing or unknown ({label!r}); "
            f"it must be one of {DATASET_LABELS}"
        )
    return label


@_equation("EQ-MEAS-QC-008")
def _check_format(fmt: TextFormat) -> None:
    """Refuse a text format that the stored raw text cannot replay.

    The campaign stores the raw text and re-reads it on resume. Comma text
    goes to the indication reader as it is; tab-separated text and JSON Lines
    are first written as comma text by
    :func:`~uncertis.measurement.indication_csv_text`. A decimal comma and a
    units row or units line are not replayed.

    Args:
        fmt: The text format.

    Raises:
        ManifestIngestError: If the format is not a comma or tab delimiter
            with a decimal point, or JSON Lines, or it has a units row or
            units line.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    if isinstance(fmt, JsonlFormat):
        bad = fmt.units_line
    else:
        bad = fmt.delimiter not in (",", "\t") or fmt.decimal != "." or fmt.units_row
    if bad:
        raise ManifestIngestError(
            "format: a campaign replays its raw text through the indication "
            "reader, so only comma-separated or tab-separated text with a "
            "decimal point, or JSON Lines, without a units row or units line, "
            "is accepted"
        )


@_equation("EQ-MEAS-OBS-005")
def _check_columns(
    manifest: DatasetManifest,
    schema: Sequence[str],
    unit: str,
    reference_unit: str,
) -> None:
    """Check the declared columns and units against the campaign.

    Args:
        manifest: The dataset manifest.
        schema: Columns the campaign requires in the file.
        unit: Unit symbol of the campaign indications (empty: not checked).
        reference_unit: Unit symbol of the campaign references (empty: not
            checked).

    Raises:
        ManifestIngestError: If a required column is not declared, a column
            has the wrong type, or a declared unit differs from the
            campaign's.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    columns = {c.name: c for c in manifest.columns}
    needed = [*REQUIRED_COLUMNS, *schema]
    absent = sorted({c for c in needed if c not in columns})
    if absent:
        raise ManifestIngestError(f"schema: columns {absent} are not declared")
    for name in ("reference", "indication"):
        if columns[name].dtype == "text":
            raise ManifestIngestError(f"schema: column {name!r} must be numeric")
    for name in ("reference", "indication"):
        extra = [tok for tok in columns[name].missing_tokens if tok != ""]
        if extra:
            raise ManifestIngestError(
                f"schema: column {name!r} declares the missing-value tokens "
                f"{extra}; the indication reader knows only an empty cell, so "
                "such a token would be read as a number"
            )
    if columns["unit"].dtype != "text":
        raise ManifestIngestError("schema: column 'unit' must be text")
    for name, wanted in (("indication", unit), ("reference", reference_unit)):
        if wanted and columns[name].unit != wanted:
            raise ManifestIngestError(
                f"units: column {name!r} is declared in {columns[name].unit!r}, "
                f"the campaign uses {wanted!r}"
            )


@_equation("EQ-MEAS-OBS-005")
def _check_row_units(table: IngestTable, manifest: DatasetManifest) -> None:
    """Refuse rows whose ``unit`` cell differs from the declared unit.

    Args:
        table: The ingested table.
        manifest: The manifest that declared the columns.

    Raises:
        ManifestIngestError: If a ``unit`` cell differs from the declared
            unit of the ``indication`` column.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    declared = next(c.unit for c in manifest.columns if c.name == "indication")
    i = table.column_index("unit")
    bad = [r.record for r in table.rows if r.values[i] != declared]
    if bad:
        raise ManifestIngestError(
            f"units: {len(bad)} rows have a unit cell other than {declared!r} "
            f"(records {bad[:5]})"
        )


@_equation("EQ-MEAS-OBS-006")
def _check_splits(
    manifest: DatasetManifest, table: IngestTable
) -> tuple[dict[str, dict[str, int]], dict[str, bool]]:
    """Run the existing split checks on every declared split.

    Each declaration is rebuilt (which refuses a unit in two parts and a
    wrong part digest), every row of the table is assigned to a part (which
    refuses a unit the declaration does not contain) and the plan is
    recomputed from its seed for the report.

    Args:
        manifest: The manifest with its splits.
        table: The ingested table.

    Returns:
        Row counts per part for each split id, and whether each split is
        reproduced by its seed and fractions.

    Raises:
        ManifestIngestError: If a declaration leaks a unit between parts or
            the data hold a unit outside it.

    References:
        [EQ-MEAS-OBS-006]. No mathematical equation is evaluated.

    """
    counts: dict[str, dict[str, int]] = {}
    reproduced: dict[str, bool] = {}
    for split in manifest.splits:
        try:
            checked = SplitDeclaration.from_dict(split.as_dict())
            assigned = assign_rows(table, checked)
        except ValueError as error:
            raise ManifestIngestError(f"split: {split.split_id!r}: {error}") from None
        counts[split.split_id] = {p: len(ids) for p, ids in assigned.items()}
        try:
            verify_split_plan(checked)
            reproduced[split.split_id] = True
        except ValueError:
            reproduced[split.split_id] = False
    return counts, reproduced


@_equation("EQ-MEAS-OBS-005")
@_equation("EQ-MEAS-OBS-006")
@_source(
    "REF-NIST-FIPS-180-4",
    where="Section 6.2",
    review="locator_checked",
    relation="background",
)
def build_dataset_record(
    manifest: DatasetManifest,
    table: IngestTable,
    raw: bytes,
    fmt: TextFormat,
    *,
    campaign_config_sha256: str,
    plan_id: str,
    schema: Sequence[str],
) -> dict[str, Any]:
    """Return the dataset record that is derived from a manifest and its file.

    Every field is a function of the manifest, the bytes, the text format and
    the plan, so it can be recomputed when a saved record is resumed.

    Args:
        manifest: The dataset manifest.
        table: The table read from ``raw`` with ``fmt``.
        raw: The bytes that were hashed and parsed.
        fmt: The text format.
        campaign_config_sha256: Configuration hash of the campaign.
        plan_id: Plan the data belong to.
        schema: Columns the campaign requires.

    Returns:
        The record, without the ``expected_digest_pinned`` flag.

    Raises:
        ManifestIngestError: If a declared split leaks a unit or does not
            cover the data.

    References:
        [REF-NIST-FIPS-180-4], [EQ-MEAS-OBS-005], [EQ-MEAS-OBS-006]. No
        mathematical equation is evaluated.

    """
    counts, reproduced = _check_splits(manifest, table)
    config = {
        "stage": "campaign_ingest",
        "campaign_config_sha256": campaign_config_sha256,
        "plan_id": plan_id,
        "schema": list(schema),
    }
    record = {
        "manifest": manifest.as_dict(),
        "manifest_digest": manifest.digest(),
        "label": manifest.label,
        "file_path": table.file_path,
        "file_sha256": hashlib.sha256(raw).hexdigest(),
        "file_size": len(raw),
        "csv_format": fmt.as_dict(),
        "table_digest": table.content_digest(),
        "n_rows": len(table.rows),
        "split_row_counts": counts,
        "split_reproduced": reproduced,
        "transformations": [t.as_dict() for t in manifest.transformations],
        "derived_cache_key": derived_cache_key(
            manifest, config, parse_format=fmt.as_dict()
        ),
    }
    return json.loads(json.dumps(record, allow_nan=False))  # type: ignore[no-any-return]


@_equation("EQ-MEAS-OBS-005")
@_equation("EQ-MEAS-QC-008")
@_source(
    "REF-NIST-FIPS-180-4",
    where="Section 6.2",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (nvlpubs.nist.gov).",
)
def prepare_manifest_batch(
    manifest: DatasetManifest,
    root: str | Path,
    *,
    path: str | None,
    format: TextFormat | None,  # noqa: A002
    limits: ResourceLimits | None,
    expected_digest: str | None,
    plan_id: str,
    schema: Sequence[str],
    campaign_config_sha256: str,
    unit: str,
    reference_unit: str,
    synthetic: bool,
    seed_label: str = "",
) -> PreparedBatch:
    """Check a manifest and its file and return the raw text and a record.

    The manifest is first rebuilt with ``DatasetManifest.from_json(
    manifest.to_json())``, so every invariant of a stored manifest holds for
    the object that is ingested and a manifest changed after construction is
    judged exactly as a resumed record is. The order is then: label, expected
    digest, text format, declared columns and units, the verification of
    every raw file of the manifest, one verified read of the bytes, the read
    through :func:`~uncertis.measurement.read_dataset_csv` (a second verified
    read, so a file changed after verification is refused), the unit cells
    and the splits. Error messages name files by their published relative
    path and never by an absolute path.

    Args:
        manifest: The dataset manifest.
        root: Data directory the manifest paths are relative to.
        path: Relative path of the file to ingest; may be ``None`` when the
            manifest lists one file.
        format: Text format; defaults to the one the manifest declares in its
            ``parser`` (comma text if it declares none) with ``record_id``
            as the row identifier.
        limits: Resource limits for reading.
        expected_digest: Manifest digest pinned from a trusted record, or
            ``None``; a different digest is refused.
        plan_id: Plan the data belong to (part of the cache key).
        schema: Columns the campaign requires.
        campaign_config_sha256: Configuration hash of the campaign (part of
            the cache key).
        unit: Campaign indication unit; empty skips the comparison.
        reference_unit: Campaign reference unit; empty skips the comparison.
        synthetic: Whether the campaign is declared synthetic.
        seed_label: Seed label of generated data; a non-empty label is
            refused for a real or reference dataset.

    Returns:
        The raw text and the dataset record.

    Raises:
        ManifestIngestError: If any check fails; the message names the check.

    References:
        [REF-NIST-FIPS-180-4, Section 6.2], [EQ-MEAS-OBS-005], [EQ-MEAS-QC-008]. No
        mathematical equation is evaluated.

    """
    _check_label(manifest)
    try:
        manifest = DatasetManifest.from_json(manifest.to_json())
    except (ValueError, TypeError) as error:
        raise ManifestIngestError(f"manifest: {error}") from None
    label = manifest.label
    if synthetic and label in ("real_data", "reference_product"):
        raise ManifestIngestError(
            f"label: the campaign is declared synthetic, so a {label} dataset "
            "is refused"
        )
    if seed_label and label in ("real_data", "reference_product"):
        raise ManifestIngestError(
            f"label: a seed label marks generated data, so a {label} dataset "
            "cannot carry one"
        )
    if expected_digest is not None and manifest.digest() != expected_digest:
        raise ManifestIngestError(
            "verification: the manifest digest differs from the expected digest"
        )
    if format is None:
        kind = declared_text_format(manifest)
        fmt: TextFormat = (
            JsonlFormat(id_column="record_id")
            if kind == "jsonl"
            else CsvFormat.tsv(id_column="record_id")
            if kind == "tsv"
            else CsvFormat(id_column="record_id")
        )
    else:
        fmt = format
    _check_format(fmt)
    _check_columns(manifest, schema, unit, reference_unit)
    bounds = limits or ResourceLimits()
    try:
        manifest.verify(root)
    except (ValueError, OSError) as error:
        raise ManifestIngestError(f"verification: {_describe(error)}") from None
    try:
        raw = manifest.read_verified(root, path, limits=bounds)
    except (ValueError, OSError) as error:
        raise ManifestIngestError(f"read: {_describe(error)}") from None
    try:
        table = read_dataset_table(
            manifest,
            root,
            path,
            format=fmt,
            limits=bounds,
            on_invalid="refuse",
            on_duplicate="refuse",
        )
    except DatasetFormatError as error:
        raise ManifestIngestError(f"format: {error}") from None
    except (ValueError, OSError) as error:
        raise ManifestIngestError(f"read: {_describe(error)}") from None
    _check_row_units(table, manifest)
    try:
        text = raw.decode("utf-8")
        indication = text
        if format_kind(fmt) != "csv":
            indication = indication_csv_text(raw, manifest, fmt, limits=bounds)
            # The record is replayed under the default limits (the apply step
            # and the resume check do not know the caller's), so a file that
            # would not replay is refused now, before anything is committed.
            replay = ResourceLimits()
            read_dataset_table(
                manifest,
                root,
                path,
                format=fmt,
                limits=replay,
                on_invalid="refuse",
                on_duplicate="refuse",
            )
            indication_csv_text(raw, manifest, fmt, limits=replay)
    except (ValueError, OSError) as error:
        raise ManifestIngestError(
            f"read: {_describe(error)} (a record is replayed under the default "
            "resource limits, so the file must pass them too)"
            if isinstance(error, ResourceLimitError)
            else f"read: {_describe(error)}"
        ) from None
    dataset = build_dataset_record(
        manifest,
        table,
        raw,
        fmt,
        campaign_config_sha256=campaign_config_sha256,
        plan_id=plan_id,
        schema=schema,
    )
    dataset["expected_digest_pinned"] = expected_digest is not None
    return PreparedBatch(text, dataset, indication)


@_equation("EQ-MEAS-OBS-005")
def manifest_from_record(dataset: Mapping[str, Any]) -> DatasetManifest:
    """Rebuild the manifest stored in a dataset record.

    Args:
        dataset: The ``dataset`` mapping of an ``ingest`` event payload.

    Returns:
        The manifest; its digest equals the stored manifest digest.

    Raises:
        ValueError: If the stored manifest is malformed or its digest does
            not match.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    document = {**dataset["manifest"], "manifest_digest": dataset["manifest_digest"]}
    return DatasetManifest.from_json(canonical_json(document))


@_equation("EQ-MEAS-QC-008")
def indication_text(payload: Mapping[str, Any]) -> str:
    """Return the text the indication reader parses for an ingest payload.

    For raw text without a manifest and for a comma-separated file this is
    the stored text itself, so those events read exactly as before. For
    tab-separated text and JSON Lines it is the stored text written as comma
    text by :func:`~uncertis.measurement.indication_csv_text`, from the
    manifest and the text format of the dataset record.

    Args:
        payload: Payload of an ``ingest`` event.

    Returns:
        The text.

    Raises:
        ValueError: If the stored dataset record is malformed or the stored
            text does not read in its declared format.

    References:
        [EQ-MEAS-QC-008]. No mathematical equation is evaluated.

    """
    raw: str = payload["raw_csv"]
    dataset = payload.get("dataset")
    if dataset is None:
        return raw
    fmt = text_format_from_dict(dataset["csv_format"])
    if format_kind(fmt) == "csv":
        return raw
    return indication_csv_text(raw.encode("utf-8"), manifest_from_record(dataset), fmt)


@_equation("EQ-MEAS-OBS-005")
@_equation("EQ-MEAS-QC-008")
def _table_from_text(
    manifest: DatasetManifest, path: str, raw: bytes, fmt: TextFormat
) -> IngestTable:
    """Read stored bytes through the manifest reader, as at ingestion.

    The bytes are written under a temporary directory at the manifest path
    and read with :func:`~uncertis.measurement.read_dataset_table`, so the
    same reader that checked the file checks the stored text.

    Args:
        manifest: The rebuilt manifest.
        path: Relative path of the ingested file.
        raw: The stored bytes.
        fmt: The stored text format.

    Returns:
        The table.

    Raises:
        ValueError: If the path is not a file of the manifest, the bytes do
            not match its hash, or the file does not read.

    References:
        [EQ-MEAS-OBS-005], [EQ-MEAS-QC-008]. No mathematical equation is
        evaluated.

    """
    if path not in {f.path for f in manifest.files}:
        raise ValueError("the stored file path is not a file of the manifest")
    try:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
            return read_dataset_table(
                manifest,
                directory,
                path,
                format=fmt,
                on_invalid="refuse",
                on_duplicate="refuse",
            )
    except OSError as error:
        raise ValueError(_describe(error)) from None


@_equation("EQ-MEAS-OBS-005")
@_source(
    "REF-NIST-FIPS-180-4",
    where="Section 6.2",
    review="locator_checked",
    relation="background",
)
def check_dataset_record(
    payload: Mapping[str, Any], *, config_sha256: str, synthetic: bool
) -> None:
    """Check that an ingest payload agrees with its dataset record.

    The label must be registered and equal the manifest's, the manifest must
    rebuild to the stored digest, the file entry must name the stored hash,
    and the stored raw text must have that hash. Then every other field is
    derived again from the manifest, the stored text, the campaign
    configuration hash, the plan and the schema, and must equal the stored
    value: file size, text format, table digest, row count, split row counts,
    whether each split is reproduced from its seed, transformation steps and
    derived-cache key. The flag ``expected_digest_pinned`` cannot be derived
    and is only required to be a boolean. A record that was edited into a
    different but consistent whole (a manifest rewritten with its digest
    recomputed and the chain re-hashed) passes: the record is checked for
    self-consistency, not authenticated.

    Args:
        payload: Payload of an ``ingest`` event that holds ``dataset``.
        config_sha256: Configuration hash of the resumed campaign.
        synthetic: Whether the campaign is declared synthetic.

    Raises:
        ValueError: If any of these checks fails.

    References:
        [REF-NIST-FIPS-180-4], [EQ-MEAS-OBS-005]. No mathematical equation is
        evaluated.

    """
    dataset = payload["dataset"]
    label = dataset["label"]
    if label not in DATASET_LABELS:
        raise ValueError(f"the dataset label {label!r} is missing or unknown")
    manifest = manifest_from_record(dataset)
    if manifest.label != label:
        raise ValueError("the dataset label differs from its manifest")
    if label in ("real_data", "reference_product") and (
        synthetic or payload.get("seed_label")
    ):
        raise ValueError(f"a {label} dataset cannot be synthetic or carry a seed")
    if not isinstance(dataset["expected_digest_pinned"], bool):
        raise ValueError("expected_digest_pinned must be true or false")
    entries = {f.path: f.sha256 for f in manifest.files}
    if entries.get(dataset["file_path"]) != dataset["file_sha256"]:
        raise ValueError("the file hash is not the one the manifest lists")
    raw = payload["raw_csv"].encode("utf-8")
    if hashlib.sha256(raw).hexdigest() != dataset["file_sha256"]:
        raise ValueError("the stored raw text does not match the manifest hash")
    fmt = text_format_from_dict(dataset["csv_format"])
    try:
        _check_format(fmt)
        table = _table_from_text(manifest, dataset["file_path"], raw, fmt)
        again = build_dataset_record(
            manifest,
            table,
            raw,
            fmt,
            campaign_config_sha256=config_sha256,
            plan_id=payload["plan_id"],
            schema=payload["schema"],
        )
    except ManifestIngestError as error:
        raise ValueError(str(error)) from None
    again["expected_digest_pinned"] = dataset["expected_digest_pinned"]
    differ = sorted(k for k in {*again, *dataset} if again.get(k) != dataset.get(k))
    if differ:
        raise ValueError(f"fields differ from their re-derivation: {differ}")


@_equation("EQ-MEAS-OBS-006")
def _split_report(
    manifest: DatasetManifest,
    dataset: Mapping[str, Any],
    batches: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Return the split declarations of a manifest for the report.

    Args:
        manifest: The rebuilt manifest.
        dataset: The dataset record of one batch of that manifest (the
            reproduction flags depend on the manifest only).
        batches: Every batch ingested from that manifest.

    Returns:
        One entry per split: declaration, digest, whether it is reproduced
        from its seed and the row counts summed over all those batches.

    References:
        [EQ-MEAS-OBS-006]. No mathematical equation is evaluated.

    """
    out = []
    for split in manifest.splits:
        totals: dict[str, int] = {name: 0 for name, _ in split.parts}
        for b in batches:
            for part, n in b["split_row_counts"].get(split.split_id, {}).items():
                totals[part] += n
        out.append(
            {
                "declaration": split.as_dict(),
                "digest": split.digest(),
                "reproduced_from_seed": dataset["split_reproduced"][split.split_id],
                "row_counts": totals,
            }
        )
    return out


@_source(
    "REF-UNCERTIS-REPORTING",
    where="docs/references.md#ref-uncertis-reporting",
    relation="background",
)
def _batches(events: Sequence[Any]) -> list[dict[str, Any]]:
    """Return one summary per ingest event of a campaign record.

    Args:
        events: The campaign events.

    Returns:
        Batch summaries in ingestion order; ``label`` is ``"unlabelled"``
        for a batch that was ingested as raw text without a manifest.

    References:
        [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

    """
    out = []
    for event in events:
        if event.kind != "ingest":
            continue
        p = event.payload
        base: dict[str, Any] = {
            "batch_id": p["batch_id"],
            "event_sequence": event.sequence,
            "plan_id": p["plan_id"],
            "n_records": p["n_complete"] + p["n_excluded"],
            "n_complete": p["n_complete"],
            "n_excluded": p["n_excluded"],
            "content_sha256": p["content_sha256"],
            "seed_label": p.get("seed_label", ""),
        }
        if "dataset" in p:
            d = p["dataset"]
            base |= {
                "origin": "manifest",
                "label": d["label"],
                "manifest_digest": d["manifest_digest"],
                "file_path": d["file_path"],
                "file_sha256": d["file_sha256"],
                "derived_cache_key": d["derived_cache_key"],
                "split_row_counts": d["split_row_counts"],
                "csv_format": d["csv_format"],
                "expected_digest_pinned": d["expected_digest_pinned"],
            }
        else:
            base |= {
                "origin": "raw_text",
                "label": _UNLABELLED,
                "manifest_digest": None,
                "file_path": None,
                "file_sha256": None,
                "derived_cache_key": None,
                "split_row_counts": {},
                "csv_format": None,
                "expected_digest_pinned": None,
            }
        out.append(base)
    return out


@_source("REF-W3C-PROV-2013", where=None, relation="background")
def _datasets(
    events: Sequence[Any], batches: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Return one provenance entry per distinct manifest digest.

    Args:
        events: The campaign events.
        batches: The batch summaries from :func:`_batches`.

    Returns:
        Provenance entries in order of first ingestion.

    References:
        [REF-W3C-PROV-2013]. No mathematical equation is evaluated.

    """
    first: dict[str, Mapping[str, Any]] = {}
    for event in events:
        if event.kind == "ingest" and "dataset" in event.payload:
            first.setdefault(
                event.payload["dataset"]["manifest_digest"], event.payload["dataset"]
            )
    out = []
    for digest, d in first.items():
        manifest = manifest_from_record(d)
        last = next(
            e.payload["dataset"]
            for e in reversed(events)
            if e.kind == "ingest"
            and "dataset" in e.payload
            and e.payload["dataset"]["manifest_digest"] == digest
        )
        mine = [b for b in batches if b["manifest_digest"] == digest]
        out.append(
            {
                "dataset_id": manifest.dataset_id,
                "manifest_digest": digest,
                "label": manifest.label,
                "label_text": _LABEL_TEXT[manifest.label],
                "source": manifest.source.as_dict(),
                "license_note": manifest.license_note,
                "files": [f.as_dict() for f in manifest.files],
                "parser": manifest.parser,
                "parser_version": manifest.parser_version,
                "data_schema_version": manifest.data_schema_version,
                "columns": [c.as_dict() for c in manifest.columns],
                "time_scale": manifest.time_scale,
                "epoch": manifest.epoch,
                "quality_flags": dict(manifest.quality_flags),
                "uncertainty_fields": dict(manifest.uncertainty_fields),
                "transformations": [t.as_dict() for t in manifest.transformations],
                "splits": _split_report(manifest, last, mine),
                "batch_ids": [b["batch_id"] for b in mine],
                "derived_cache_keys": {
                    b["batch_id"]: b["derived_cache_key"] for b in mine
                },
                "expected_digest_pinned": {
                    b["batch_id"]: b["expected_digest_pinned"] for b in mine
                },
            }
        )
    return out


@_source("REF-W3C-PROV-2013", where=None, relation="background")
def _real_data_claim(
    batches: Sequence[Mapping[str, Any]], synthetic: bool
) -> dict[str, Any]:
    """Decide whether the campaign data may be called real data.

    Args:
        batches: The batch summaries.
        synthetic: Whether the campaign is declared synthetic.

    Returns:
        ``{"allowed": bool, "reasons": [...]}``; the reasons list every
        obstacle.

    References:
        [REF-W3C-PROV-2013]. No mathematical equation is evaluated.

    """
    reasons = []
    if not batches:
        reasons.append("no data were ingested")
    if synthetic:
        reasons.append("the campaign is declared synthetic")
    for b in batches:
        if b["label"] != "real_data":
            reasons.append(f"batch {b['batch_id']} is labelled {b['label']}")
        if b.get("seed_label"):
            reasons.append(f"batch {b['batch_id']} records a synthetic seed label")
    return {"allowed": not reasons, "reasons": reasons}


@_equation("EQ-MEAS-OBS-005")
@_source(
    "REF-UNCERTIS-REPORTING",
    where="docs/references.md#ref-uncertis-reporting",
    relation="background",
)
@_source("REF-W3C-PROV-2013", where=None, relation="background")
@_scientific_method(
    "uncertis.campaign_data_report", operation="workflow.campaign.data_report"
)
def campaign_data_report(
    campaign: Any, *, claim: str = "as_recorded"
) -> dict[str, Any]:
    """Build the data report of a campaign from its record.

    Only the campaign record is read (its events and configuration); no file
    is opened. The dataset records are not checked here: they were checked
    when the batch was ingested and are derived again from the stored
    manifest and text when a saved record is resumed. The report states what
    the record says; it cannot show that the record is authentic.

    Args:
        campaign: An :class:`~uncertis.workflow.ExperimentCampaign`.
        claim: ``"as_recorded"`` (default) states the labels; ``"real_data"``
            additionally demands that every ingested batch is labelled
            ``real_data`` and that the campaign is not declared synthetic.

    Returns:
        A JSON-safe mapping with the keys ``schema``, ``statement``,
        ``campaign``, ``overall_label``, ``real_data_claim``, ``datasets``,
        ``batches``, ``analysis_steps``, ``not_covered`` and
        ``report_sha256``.

    Raises:
        DataClaimError: If ``claim="real_data"`` and any batch is labelled
            simulated, analytic benchmark, reference product or unlabelled,
            or the campaign is synthetic, or nothing was ingested.
        ValueError: If ``claim`` is unknown or a stored dataset record is
            inconsistent.

    References:
        [REF-W3C-PROV-2013], [REF-UNCERTIS-REPORTING], [EQ-MEAS-OBS-005]. No
        mathematical equation is evaluated.

    """
    if claim not in _CLAIMS:
        raise ValueError(f"claim must be one of {_CLAIMS}")
    record = campaign.to_dict()
    events = campaign.events
    config = record["config"]
    batches = _batches(events)
    verdict = _real_data_claim(batches, bool(config["synthetic"]))
    if claim == "real_data" and not verdict["allowed"]:
        raise DataClaimError(
            "the data cannot be called real data: " + "; ".join(verdict["reasons"])
        )
    labels = sorted({b["label"] for b in batches})
    overall = "none" if not labels else labels[0] if len(labels) == 1 else "mixed"
    steps = [
        {
            "sequence": e.sequence,
            "kind": e.kind,
            "state_after": e.state_after,
            "summary": str(e.payload.get("summary", "")),
        }
        for e in events
        if e.kind != "created"
    ]
    body: dict[str, Any] = {
        "schema": CAMPAIGN_DATA_REPORT_SCHEMA,
        "statement": REPORT_STATEMENT,
        "campaign": {
            "name": config["name"],
            "state": record["state"],
            "synthetic": bool(config["synthetic"]),
            "config_sha256": record["config_sha256"],
            "evidence_sha256": record["evidence_sha256"],
            "head_sha256": record["head_sha256"],
            "n_events": len(events),
        },
        "overall_label": overall,
        "real_data_claim": verdict,
        "datasets": _datasets(events, batches),
        "batches": batches,
        "analysis_steps": steps,
        "not_covered": list(_NOT_COVERED),
    }
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    body["report_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return json.loads(json.dumps(body, allow_nan=False))  # type: ignore[no-any-return]


@_source(
    "REF-UNCERTIS-REPORTING",
    where="docs/references.md#ref-uncertis-reporting",
    relation="background",
)
@_scientific_method(
    "uncertis.campaign_data_report_json",
    operation="workflow.campaign.data_report_rendering",
)
def campaign_data_report_json(report: Mapping[str, Any]) -> str:
    """Return a report as deterministic JSON text (sorted keys, indent 2).

    Args:
        report: A mapping from :func:`campaign_data_report`.

    Returns:
        JSON text that ends with a newline.

    References:
        [REF-UNCERTIS-REPORTING]. No mathematical equation is evaluated.

    """
    return json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"


@_source(
    "REF-UNCERTIS-REPORTING",
    where="docs/references.md#ref-uncertis-reporting",
    relation="background",
)
@_source("REF-W3C-PROV-2013", where=None, relation="background")
@_scientific_method(
    "uncertis.campaign_data_report_markdown",
    operation="workflow.campaign.data_report_rendering",
)
def campaign_data_report_markdown(report: Mapping[str, Any]) -> str:
    """Render a short Markdown text from a data report.

    The text uses the label of each dataset as recorded and states whether a
    real-data claim is allowed; it never calls a simulated or
    analytic-benchmark dataset real data.

    Args:
        report: A mapping from :func:`campaign_data_report`.

    Returns:
        Markdown text that ends with a newline.

    References:
        [REF-UNCERTIS-REPORTING], [REF-W3C-PROV-2013]. No mathematical
        equation is evaluated.

    """
    c = report["campaign"]
    claim = report["real_data_claim"]
    lines = [
        f"# Campaign data report: {c['name']}",
        "",
        report["statement"],
        "",
        f"State: **{c['state']}**. Events: {c['n_events']}; head "
        f"`{c['head_sha256'][:12]}`; configuration `{c['config_sha256'][:12]}`; "
        f"evidence `{c['evidence_sha256'][:12]}`.",
        "",
        f"Overall label: **{report['overall_label']}**. Real-data claim: "
        + (
            "allowed."
            if claim["allowed"]
            else "no (" + "; ".join(claim["reasons"]) + ")."
        ),
        "",
        "## Batches",
        "",
        "| Batch | Plan | Origin | Label | Records | File hash | Cache key | Pinned |",
        "|---|---|---|---|---:|---|---|---|",
    ]
    for b in report["batches"]:
        file_hash = (b["file_sha256"] or "none")[:12]
        key = (b["derived_cache_key"] or "none").removeprefix("sha256:")[:12]
        pinned = {True: "yes", False: "no", None: "n/a"}[b["expected_digest_pinned"]]
        lines.append(
            f"| {b['batch_id']} | {b['plan_id']} | {b['origin']} | {b['label']} | "
            f"{b['n_records']} | `{file_hash}` | `{key}` | {pinned} |"
        )
    lines.append("")
    for d in report["datasets"]:
        s = d["source"]
        lines += [
            f"## Dataset {d['dataset_id']}",
            "",
            f"- Label: {d['label']} ({d['label_text']}).",
            f"- Manifest digest: `{d['manifest_digest']}`.",
            f"- Source: {s['institution'] or 'not given'}, "
            f"{s['product'] or 'not given'}, version {s['version'] or 'not given'}, "
            f"retrieved {s['retrieved'] or 'not given'}.",
            f"- Licence note: {d['license_note']}",
            f"- Parser: {d['parser']} {d['parser_version']}; data schema "
            f"{d['data_schema_version']}.",
            "- Raw files: "
            + ", ".join(f"{f['path']} ({f['size']} bytes)" for f in d["files"])
            + ".",
        ]
        if d["transformations"]:
            lines.append("- Transformations:")
            lines += [
                f"  - {t['step_id']}: {t['description']}" for t in d["transformations"]
            ]
        else:
            lines.append("- Transformations: none recorded.")
        if d["splits"]:
            lines.append("- Splits:")
            for sp in d["splits"]:
                decl = sp["declaration"]
                parts = ", ".join(
                    f"{p['name']} ({len(p['units'])} units, "
                    f"{sp['row_counts'].get(p['name'], 0)} rows)"
                    for p in decl["parts"]
                )
                lines.append(
                    f"  - {decl['split_id']} by {decl['unit_column']}: {parts}; "
                    f"digest `{sp['digest'][:19]}`"
                    + (
                        "."
                        if sp["reproduced_from_seed"]
                        else "; not reproduced from its seed (hand-made)."
                    )
                )
        else:
            lines.append("- Splits: none declared.")
        lines.append("")
    lines += [
        "## Analysis steps",
        "",
        "| # | Event | State after | Note |",
        "|---:|---|---|---|",
    ]
    for step in report["analysis_steps"]:
        note = step["summary"].replace("|", "/")
        lines.append(
            f"| {step['sequence']} | {step['kind']} | {step['state_after']} | {note} |"
        )
    lines += ["", "## Not covered", ""]
    lines += [f"- {item}" for item in report["not_covered"]]
    lines += ["", f"Report digest `{report['report_sha256'][:12]}`.", ""]
    return "\n".join(lines)
