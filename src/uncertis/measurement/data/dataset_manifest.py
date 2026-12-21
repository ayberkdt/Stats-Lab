"""Immutable dataset manifests with raw-file hashes, schema checks and cache keys.

A :class:`DatasetManifest` names a dataset and everything needed to refuse a
silently changed input: where it came from (:class:`SourceInfo`), what may be
done with it (a licence note), the raw files with byte size and SHA-256
(:class:`RawFile`), the parser and schema version, the columns with their
units and missing-value tokens (:class:`ColumnSpec`), the time scale and
epoch, the meaning of quality flags and uncertainty fields, the
transformation history and the pre-registered splits
(:class:`SplitDeclaration`). A dataset carries one label (real data,
reference product, simulated or analytic benchmark) so that a fit on
synthetic data cannot be reported as a fit on real data.

The manifest has a canonical JSON form (sorted keys, no whitespace, no
``NaN`` or infinity, a schema version) and a SHA-256 digest of that text
[EQ-MEAS-OBS-005]. :meth:`DatasetManifest.verify` recomputes the size and hash
of every raw file and refuses a mismatch, a missing file and a path that
leaves the data directory. A hash is an integrity check against accidental or
unannounced change; it does not show who produced the file and says nothing
about calibration or traceability. :func:`derived_cache_key` combines the raw
hashes with the parser version and configuration, so a changed file or
configuration changes the key.

Experimental (unreleased; ADR-0355).

References:
    [REF-NIST-FIPS-180-4], [REF-W3C-PROV-2013]. Equation [EQ-MEAS-OBS-005].

"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core.evidence_records import canonical_json, sha256_digest
from uncertis.core.timescales import TimeScale
from uncertis.core.units import unit as lookup_unit
from uncertis.measurement.data.limits import (
    ResourceLimitError,
    ResourceLimits,
    load_json_limited,
)
from uncertis.measurement.data.provenance import ProvenanceNode

__all__ = [
    "COLUMN_DTYPES",
    "DATASET_LABELS",
    "MANIFEST_SCHEMA_VERSION",
    "MISSING_POLICIES",
    "ColumnSpec",
    "DatasetManifest",
    "ManifestVerificationError",
    "RawFile",
    "SchemaDriftError",
    "SourceInfo",
    "SplitDeclaration",
    "TransformationStep",
    "VerificationReport",
    "derived_cache_key",
    "sha256_file",
]

MANIFEST_SCHEMA_VERSION = 1
"""Schema version written to and required from manifest JSON."""

MANIFEST_KIND = "dataset_manifest"
"""Record kind written into every manifest document."""

DATASET_LABELS = ("real_data", "reference_product", "simulated", "analytic_benchmark")
"""Allowed dataset labels; they are never merged."""

COLUMN_DTYPES = ("float", "int", "text")
"""Allowed column types."""

MISSING_POLICIES = ("keep", "refuse")
"""What a reader does with a missing value: keep it as missing or refuse."""

_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_DRIVE = re.compile(r"[A-Za-z]:")
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", re.ASCII)
_RESERVED = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)


class ManifestVerificationError(ValueError):
    """A raw file does not match the manifest.

    Attributes:
        problems: One text per mismatch (missing file, size, hash, path).

    References:
        [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

    """

    @_source("REF-NIST-FIPS-180-4", where=None, relation="background")
    def __init__(self, problems: Sequence[str]) -> None:
        """Store the problems and build the message.

        Args:
            problems: Texts of the mismatches found.

        References:
            [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

        """
        self.problems = tuple(problems)
        super().__init__("; ".join(self.problems))


class SchemaDriftError(ValueError):
    """A file's columns or units differ from the declared schema.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """


@_equation("EQ-MEAS-OBS-005")
def _text(value: object, name: str, *, allow_empty: bool = False) -> str:
    """Return a text value, optionally allowing the empty string.

    Args:
        value: Candidate text.
        name: Field name for the message.
        allow_empty: Whether the empty string is accepted.

    Returns:
        The text.

    Raises:
        ValueError: If it is not text, or is blank when not allowed.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    if not isinstance(value, str):
        raise ValueError(f"{name} must be text")
    if not allow_empty and not value.strip():
        raise ValueError(f"{name} must be nonempty text")
    return value


@_equation("EQ-MEAS-OBS-005")
def _exact_keys(document: object, expected: Iterable[str], name: str) -> dict[str, Any]:
    """Require a mapping with exactly the expected keys.

    Args:
        document: Parsed JSON value.
        expected: The keys that must be present and no others.
        name: Record name for the message.

    Returns:
        The mapping as a dictionary.

    Raises:
        ValueError: If it is not a mapping, a key is missing or an
            unknown key is present.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    if not isinstance(document, Mapping):
        raise ValueError(f"{name} must be an object")
    want = set(expected)
    have = set(document)
    if want != have:
        raise ValueError(
            f"{name} keys differ: missing {sorted(want - have)}, "
            f"unknown {sorted(have - want)}"
        )
    return dict(document)


@_equation("EQ-MEAS-OBS-005")
def _safe_relative_path(path: object) -> str:
    """Return a relative POSIX path, refusing anything that could escape.

    Args:
        path: Candidate path text.

    Returns:
        The path unchanged.

    Raises:
        ValueError: If it is empty, absolute, has a drive letter or colon, a
            backslash, a NUL character, an empty, ``.`` or ``..`` segment,
            a segment with a leading or trailing space or a trailing dot
            (Windows drops them, so ``raw.csv.`` would alias ``raw.csv``),
            or a Windows device name such as ``NUL`` or ``COM1``.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    text = _text(path, "file path")
    if "\x00" in text or "\\" in text or ":" in text or _DRIVE.match(text):
        raise ValueError(f"file path {text!r} is not a plain relative path")
    if text.startswith("/"):
        raise ValueError(f"file path {text!r} is absolute")
    for segment in text.split("/"):
        if segment in ("", ".", ".."):
            raise ValueError(f"file path {text!r} has the segment {segment!r}")
        if segment != segment.strip() or segment.endswith("."):
            raise ValueError(
                f"file path {text!r}: segment {segment!r} has a leading or "
                "trailing space or a trailing dot, which Windows rewrites"
            )
        if segment.split(".")[0].upper() in _RESERVED:
            raise ValueError(f"file path {text!r}: {segment!r} is a device name")
    return text


@_source(
    "REF-NIST-FIPS-180-4",
    where="Section 6.2",
    review="locator_checked",
    relation="background",
)
def sha256_file(path: str | Path, *, chunk_size: int = 1 << 20) -> tuple[int, str]:
    """Return the byte size and SHA-256 hex digest of a file, read in chunks.

    Args:
        path: File to hash.
        chunk_size: Bytes per read.

    Returns:
        ``(size, hex digest)``; the file is read once, never fully in memory.

    Raises:
        ValueError: If ``chunk_size`` is not positive.

    References:
        [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
            size += len(chunk)
    return size, digest.hexdigest()


@_equation("EQ-MEAS-OBS-005")
def _resolve_under(root: Path, relative: str) -> Path:
    """Resolve a validated relative path under ``root``, refusing escapes.

    Args:
        root: Data directory.
        relative: Path from a manifest entry.

    Returns:
        The resolved path inside ``root``.

    Raises:
        ManifestVerificationError: If the resolved path is outside ``root``
            (for example through a symbolic link).

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """
    base = root.resolve()
    target = (base / relative).resolve()
    if not target.is_relative_to(base):
        raise ManifestVerificationError([f"{relative!r} resolves outside the root"])
    return target


@dataclass(frozen=True)
class RawFile:
    """One raw file: relative path, byte size and SHA-256.

    Attributes:
        path: Relative POSIX path below the data directory; no ``..``, no
            absolute path, no drive letter, no backslash.
        size: Size in bytes.
        sha256: Lowercase hexadecimal SHA-256 of the bytes.

    References:
        [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

    """

    path: str
    size: int
    sha256: str

    @_source(
        "REF-NIST-FIPS-180-4",
        where="Section 6.2",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (nvlpubs.nist.gov).",
    )
    def __post_init__(self) -> None:
        """Validate the path, size and digest text.

        Raises:
            ValueError: If the path is unsafe, the size is not a
                non-negative integer or the digest is not 64 hex digits.

        References:
            [REF-NIST-FIPS-180-4, Section 6.2]. No mathematical equation is evaluated.

        """
        _safe_relative_path(self.path)
        if isinstance(self.size, bool) or not isinstance(self.size, int):
            raise ValueError("size must be an integer")
        if self.size < 0:
            raise ValueError("size must be nonnegative")
        if not isinstance(self.sha256, str) or not _HEX64.match(self.sha256):
            raise ValueError("sha256 must be 64 lowercase hexadecimal digits")

    @classmethod
    @_source(
        "REF-NIST-FIPS-180-4",
        where="Section 6.2",
        review="locator_checked",
        relation="background",
    )
    def from_file(cls, root: str | Path, relative: str) -> RawFile:
        """Record the size and hash of an existing file.

        Args:
            root: Data directory.
            relative: Relative path of the file below ``root``.

        Returns:
            The entry for the file as it is now.

        Raises:
            ValueError: If the path is unsafe.
            ManifestVerificationError: If the path leaves ``root``.
            OSError: If the file cannot be read.

        References:
            [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

        """
        _safe_relative_path(relative)
        size, digest = sha256_file(_resolve_under(Path(root), relative))
        return cls(relative, size, digest)

    @_source("REF-NIST-FIPS-180-4", where=None, relation="background")
    def as_dict(self) -> dict[str, Any]:
        """Return the entry as plain data.

        References:
            [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

        """
        return {"path": self.path, "size": self.size, "sha256": self.sha256}


@dataclass(frozen=True)
class SourceInfo:
    """Where a dataset came from.

    Attributes:
        institution: Producing institution or mission.
        product: Product identifier (name or DOI as published).
        version: Product version as published.
        locator: Exact URL or query used to obtain the files.
        retrieved: Retrieval date, ``YYYY-MM-DD``.

    Nothing here is ever filled in by the library: the fields are populated
    after retrieval and may be empty for simulated data and analytic
    benchmarks.

    References:
        [REF-W3C-PROV-2013]. No mathematical equation is evaluated.

    """

    institution: str = ""
    product: str = ""
    version: str = ""
    locator: str = ""
    retrieved: str = ""

    @_source("REF-W3C-PROV-2013", where=None, relation="background")
    def __post_init__(self) -> None:
        """Validate that every field is text and the date is ISO.

        Raises:
            ValueError: If a field is not text or ``retrieved`` is not a
                valid ``YYYY-MM-DD`` date.

        References:
            [REF-W3C-PROV-2013]. No mathematical equation is evaluated.

        """
        for name in ("institution", "product", "version", "locator", "retrieved"):
            _text(getattr(self, name), name, allow_empty=True)
        if self.retrieved:
            try:
                if not _DATE.fullmatch(self.retrieved):
                    raise ValueError(self.retrieved)
                date.fromisoformat(self.retrieved)
            except ValueError:
                raise ValueError("retrieved must be a YYYY-MM-DD date") from None

    @_source("REF-W3C-PROV-2013", where=None, relation="background")
    def as_dict(self) -> dict[str, Any]:
        """Return the source as plain data.

        References:
            [REF-W3C-PROV-2013]. No mathematical equation is evaluated.

        """
        return {
            "institution": self.institution,
            "product": self.product,
            "version": self.version,
            "locator": self.locator,
            "retrieved": self.retrieved,
        }


@dataclass(frozen=True)
class ColumnSpec:
    """Declared type, unit and missing-value handling of one column.

    Attributes:
        name: Column name as in the file header.
        dtype: ``"float"``, ``"int"`` or ``"text"``.
        unit: Registered unit symbol (numeric columns); empty for text.
        missing_tokens: Cell texts (after stripping) that mean "missing".
            ``0`` or ``0.0`` are never missing unless listed here.
        missing_policy: ``"keep"`` records a missing value as missing;
            ``"refuse"`` rejects a row with a missing value in this column.
        description: Free text.

    References:
        [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

    """

    name: str
    dtype: str = "float"
    unit: str = ""
    missing_tokens: tuple[str, ...] = ("",)
    missing_policy: str = "keep"
    description: str = ""

    @_equation("EQ-MEAS-OBS-005")
    def __post_init__(self) -> None:
        """Validate the type, unit, tokens and policy.

        Raises:
            ValueError: If the name is empty, the type or policy is
                unknown, a numeric column lacks a registered unit, a text
                column has a unit, or a token repeats.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        _text(self.name, "column name")
        if self.dtype not in COLUMN_DTYPES:
            raise ValueError(f"dtype must be one of {COLUMN_DTYPES}")
        if self.missing_policy not in MISSING_POLICIES:
            raise ValueError(f"missing_policy must be one of {MISSING_POLICIES}")
        if self.dtype == "text":
            if self.unit:
                raise ValueError("a text column has no unit")
        else:
            try:
                lookup_unit(self.unit)
            except KeyError as error:
                raise ValueError(error.args[0]) from None
        if isinstance(self.missing_tokens, str):
            raise ValueError("missing_tokens must be a tuple of texts, not one text")
        tokens = tuple(self.missing_tokens)
        if not all(isinstance(t, str) for t in tokens) or len(set(tokens)) != len(
            tokens
        ):
            raise ValueError("missing_tokens must be distinct text items")
        object.__setattr__(self, "missing_tokens", tokens)
        _text(self.description, "description", allow_empty=True)

    @_equation("EQ-MEAS-OBS-005")
    def as_dict(self) -> dict[str, Any]:
        """Return the column as plain data.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        return {
            "name": self.name,
            "dtype": self.dtype,
            "unit": self.unit,
            "missing_tokens": list(self.missing_tokens),
            "missing_policy": self.missing_policy,
            "description": self.description,
        }

    @classmethod
    @_equation("EQ-MEAS-OBS-005")
    def from_dict(cls, data: object) -> ColumnSpec:
        """Rebuild a column from :meth:`as_dict` data.

        Args:
            data: Mapping with exactly the keys written by :meth:`as_dict`.

        Returns:
            The validated column.

        Raises:
            ValueError: If keys are missing or unknown, or a value is
                invalid.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        d = _exact_keys(
            data,
            (
                "name",
                "dtype",
                "unit",
                "missing_tokens",
                "missing_policy",
                "description",
            ),
            "column",
        )
        return cls(
            d["name"],
            d["dtype"],
            d["unit"],
            tuple(d["missing_tokens"]),
            d["missing_policy"],
            d["description"],
        )


@dataclass(frozen=True)
class TransformationStep:
    """One recorded transformation of the dataset.

    Attributes:
        step_id: Identifier of the step, unique in the manifest.
        description: What was done, in words.
        parameters: Plain JSON parameters; no code is stored.

    References:
        [REF-W3C-PROV-2013]. No mathematical equation is evaluated.

    """

    step_id: str
    description: str
    parameters: Mapping[str, Any]

    @_source("REF-W3C-PROV-2013", where=None, relation="background")
    def __post_init__(self) -> None:
        """Validate the identifier and freeze a copy of the parameters.

        Raises:
            ValueError: If the identifier or description is empty or the
                parameters are not finite plain JSON data.

        References:
            [REF-W3C-PROV-2013]. No mathematical equation is evaluated.

        """
        _text(self.step_id, "step_id")
        _text(self.description, "description")
        try:
            copy = json.loads(canonical_json(dict(self.parameters)))
        except (TypeError, ValueError) as error:
            raise ValueError(f"parameters are not plain JSON data: {error}") from None
        object.__setattr__(self, "parameters", MappingProxyType(copy))

    @_source("REF-W3C-PROV-2013", where=None, relation="background")
    def as_dict(self) -> dict[str, Any]:
        """Return the step as plain data.

        References:
            [REF-W3C-PROV-2013]. No mathematical equation is evaluated.

        """
        return {
            "step_id": self.step_id,
            "description": self.description,
            "parameters": json.loads(canonical_json(dict(self.parameters))),
        }


@_source(
    "REF-NIST-FIPS-180-4",
    where="Section 6.2",
    review="locator_checked",
    relation="background",
)
def _units_digest(units: Sequence[str]) -> str:
    """Return the digest of a sorted list of unit identifiers.

    Args:
        units: Identifiers of independent units.

    Returns:
        ``"sha256:<hex>"`` of the canonical JSON of the sorted list.

    References:
        [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

    """
    return sha256_digest(canonical_json(sorted(units)))


@dataclass(frozen=True)
class SplitDeclaration:
    """A pre-registered split of independent units into named parts.

    The split is by the values of one column that names an independent
    scientific unit (a day, an instrument, an orbit arc), never by rows. The
    declaration lists the units of every part and their digests, so it can
    be stored in the manifest before any fit; adding a declaration or
    changing one changes the manifest digest.

    Attributes:
        split_id: Identifier, unique in the manifest.
        unit_column: Column holding the independent unit.
        root_seed: Root seed of the seed lineage that ordered the units.
        stage: Stage name of that lineage.
        fractions: ``(part name, fraction)`` pairs in declared order.
        parts: ``(part name, sorted units)`` pairs; parts are disjoint.

    References:
        [EQ-MEAS-OBS-006], [REF-NIST-FIPS-180-4]. No mathematical equation is
        evaluated.

    """

    split_id: str
    unit_column: str
    root_seed: int
    stage: str
    fractions: tuple[tuple[str, float], ...]
    parts: tuple[tuple[str, tuple[str, ...]], ...]

    @_equation("EQ-MEAS-OBS-006")
    def __post_init__(self) -> None:
        """Validate names and require disjoint, nonempty parts.

        Raises:
            ValueError: If an identifier is empty, a part name repeats, the
                parts and fractions disagree, a part is empty or a unit
                appears in two parts.

        References:
            [EQ-MEAS-OBS-006]. No mathematical equation is evaluated.

        """
        _text(self.split_id, "split_id")
        _text(self.unit_column, "unit_column")
        _text(self.stage, "stage")
        if isinstance(self.root_seed, bool) or not isinstance(self.root_seed, int):
            raise ValueError("root_seed must be an integer")
        if self.root_seed < 0:
            raise ValueError("root_seed must be nonnegative")
        if not all(isinstance(x, str) for _, u in self.parts for x in u):
            raise ValueError("units must be text")
        parts = tuple((str(n), tuple(sorted(u))) for n, u in self.parts)
        fractions = tuple((str(n), float(f)) for n, f in self.fractions)
        names = [n for n, _ in parts]
        if len(set(names)) != len(names) or not all(names):
            raise ValueError("part names must be distinct and nonempty")
        if names != [n for n, _ in fractions]:
            raise ValueError("fractions and parts must name the same parts in order")
        seen: dict[str, str] = {}
        for name, units in parts:
            if not units:
                raise ValueError(f"part {name!r} has no unit")
            for unit in units:
                if unit in seen:
                    raise ValueError(
                        f"unit {unit!r} is in both {seen[unit]!r} and {name!r}"
                    )
                seen[unit] = name
        object.__setattr__(self, "parts", parts)
        object.__setattr__(self, "fractions", fractions)

    @_equation("EQ-MEAS-OBS-006")
    def units(self) -> tuple[str, ...]:
        """Return every declared unit, sorted.

        References:
            [EQ-MEAS-OBS-006]. No mathematical equation is evaluated.

        """
        return tuple(sorted(u for _, units in self.parts for u in units))

    @_equation("EQ-MEAS-OBS-006")
    def part_of(self) -> dict[str, str]:
        """Return the mapping from unit to the part that holds it.

        References:
            [EQ-MEAS-OBS-006]. No mathematical equation is evaluated.

        """
        return {u: name for name, units in self.parts for u in units}

    @_source("REF-NIST-FIPS-180-4", where=None, relation="background")
    def as_dict(self) -> dict[str, Any]:
        """Return the declaration with per-part digests as plain data.

        References:
            [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

        """
        return {
            "split_id": self.split_id,
            "unit_column": self.unit_column,
            "root_seed": self.root_seed,
            "stage": self.stage,
            "fractions": [[n, f] for n, f in self.fractions],
            "parts": [
                {"name": n, "units": list(u), "digest": _units_digest(u)}
                for n, u in self.parts
            ],
        }

    @_source(
        "REF-NIST-FIPS-180-4",
        where="Section 6.2",
        review="locator_checked",
        relation="background",
    )
    def digest(self) -> str:
        """Return the SHA-256 digest of the canonical declaration.

        References:
            [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

        """
        return sha256_digest(canonical_json(self.as_dict()))

    @classmethod
    @_source(
        "REF-NIST-FIPS-180-4",
        where="Section 6.2",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (nvlpubs.nist.gov).",
    )
    def from_dict(cls, data: object) -> SplitDeclaration:
        """Rebuild a declaration, checking the stored part digests.

        Args:
            data: Mapping written by :meth:`as_dict`.

        Returns:
            The declaration.

        Raises:
            ValueError: If keys are missing or unknown, the declaration is
                invalid or a stored digest does not match its units.

        References:
            [REF-NIST-FIPS-180-4, Section 6.2]. No mathematical equation is evaluated.

        """
        d = _exact_keys(
            data,
            ("split_id", "unit_column", "root_seed", "stage", "fractions", "parts"),
            "split",
        )
        parts = []
        for entry in d["parts"]:
            p = _exact_keys(entry, ("name", "units", "digest"), "split part")
            if p["digest"] != _units_digest(p["units"]):
                raise ValueError(f"digest of split part {p['name']!r} does not match")
            parts.append((p["name"], tuple(p["units"])))
        return cls(
            d["split_id"],
            d["unit_column"],
            d["root_seed"],
            d["stage"],
            tuple((n, f) for n, f in d["fractions"]),
            tuple(parts),
        )


@dataclass(frozen=True)
class VerificationReport:
    """Result of a successful :meth:`DatasetManifest.verify`.

    Attributes:
        files_checked: Number of raw files whose size and hash matched.
        bytes_checked: Total bytes read.
        manifest_digest: Digest of the manifest that was verified.

    References:
        [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

    """

    files_checked: int
    bytes_checked: int
    manifest_digest: str


_TOP_KEYS = (
    "kind",
    "schema_version",
    "dataset_id",
    "label",
    "source",
    "license_note",
    "files",
    "parser",
    "parser_version",
    "data_schema_version",
    "columns",
    "time_scale",
    "epoch",
    "quality_flags",
    "uncertainty_fields",
    "transformations",
    "splits",
)


@dataclass(frozen=True)
class DatasetManifest:
    """Immutable description of a dataset and its raw files.

    Attributes:
        dataset_id: Identifier of the dataset.
        label: One of :data:`DATASET_LABELS`. For ``real_data`` and
            ``reference_product`` the institution, product, locator and
            retrieval date of the source must be given.
        source: Origin of the files.
        license_note: Licence and redistribution terms, or an explicit
            statement that they were not checked.
        files: Raw files with size and SHA-256; paths are unique.
        parser: Name of the reader that interprets the files.
        parser_version: Version text of that reader.
        data_schema_version: Version text of the column schema.
        columns: Columns in file order.
        time_scale: Registered time scale of the timestamps or empty.
        epoch: Epoch identifier, required exactly when a time scale is set.
        quality_flags: Meaning of each quality flag value.
        uncertainty_fields: For a column name, what it means as an
            uncertainty (standard, expanded, half-width, ...).
        transformations: Recorded steps applied after retrieval.
        splits: Pre-registered splits.

    The manifest never stores credentials; hash equality is an integrity
    check, not authenticity or calibration traceability.

    References:
        [REF-NIST-FIPS-180-4], [REF-W3C-PROV-2013], [EQ-MEAS-OBS-005]. No
        mathematical equation is evaluated.

    """

    dataset_id: str
    label: str
    source: SourceInfo
    license_note: str
    files: tuple[RawFile, ...]
    parser: str
    parser_version: str
    data_schema_version: str
    columns: tuple[ColumnSpec, ...]
    time_scale: str = ""
    epoch: str = ""
    quality_flags: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({})
    )
    uncertainty_fields: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({})
    )
    transformations: tuple[TransformationStep, ...] = ()
    splits: tuple[SplitDeclaration, ...] = ()

    @_equation("EQ-MEAS-OBS-005")
    def __post_init__(self) -> None:
        """Validate every field and freeze the mappings.

        Raises:
            ValueError: If an identifier or note is empty, the label is
                unknown, a real or reference source is incomplete, paths,
                columns, steps or splits repeat, the time scale is not
                registered, the epoch disagrees with it, or an uncertainty
                field names an unknown column.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        _text(self.dataset_id, "dataset_id")
        if self.label not in DATASET_LABELS:
            raise ValueError(f"label must be one of {DATASET_LABELS}")
        if self.label in ("real_data", "reference_product"):
            s = self.source
            if not (s.institution and s.product and s.locator and s.retrieved):
                raise ValueError(
                    f"a {self.label} manifest needs the institution, product, "
                    "locator and retrieval date of its source"
                )
        _text(self.license_note, "license_note")
        for name in ("parser", "parser_version", "data_schema_version"):
            _text(getattr(self, name), name)
        files = tuple(self.files)
        if not files:
            raise ValueError("a manifest needs at least one raw file")
        if len({f.path.casefold() for f in files}) != len(files):
            raise ValueError("raw file paths must be distinct (ignoring case)")
        columns = tuple(self.columns)
        names = [c.name for c in columns]
        if not columns or len(set(names)) != len(names):
            raise ValueError("columns must be nonempty with distinct names")
        _text(self.time_scale, "time_scale", allow_empty=True)
        if self.time_scale:
            TimeScale(self.time_scale)
            _text(self.epoch, "epoch")
        elif self.epoch:
            raise ValueError("an epoch needs a time scale")
        for mapping in (self.quality_flags, self.uncertainty_fields):
            if not all(isinstance(k, str) for k in mapping):
                raise ValueError("quality flag and uncertainty field keys must be text")
        flags = {
            k: _text(v, "quality flag meaning") for k, v in self.quality_flags.items()
        }
        fields = {
            k: _text(v, "uncertainty field meaning")
            for k, v in self.uncertainty_fields.items()
        }
        unknown = sorted(set(fields) - set(names))
        if unknown:
            raise ValueError(f"uncertainty_fields name unknown columns {unknown}")
        steps = tuple(self.transformations)
        if len({s.step_id for s in steps}) != len(steps):
            raise ValueError("transformation step ids must be distinct")
        splits = tuple(self.splits)
        if len({s.split_id for s in splits}) != len(splits):
            raise ValueError("split ids must be distinct")
        for split in splits:
            if split.unit_column not in names:
                raise ValueError(
                    f"split {split.split_id!r} uses unknown column "
                    f"{split.unit_column!r}"
                )
        object.__setattr__(self, "files", files)
        object.__setattr__(self, "columns", columns)
        object.__setattr__(self, "quality_flags", MappingProxyType(flags))
        object.__setattr__(self, "uncertainty_fields", MappingProxyType(fields))
        object.__setattr__(self, "transformations", steps)
        object.__setattr__(self, "splits", splits)

    # ------------------------------------------------------------ serialise

    @_equation("EQ-MEAS-OBS-005")
    def as_dict(self) -> dict[str, Any]:
        """Return the manifest as plain data, without its own digest.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        return {
            "kind": MANIFEST_KIND,
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "dataset_id": self.dataset_id,
            "label": self.label,
            "source": self.source.as_dict(),
            "license_note": self.license_note,
            "files": [f.as_dict() for f in self.files],
            "parser": self.parser,
            "parser_version": self.parser_version,
            "data_schema_version": self.data_schema_version,
            "columns": [c.as_dict() for c in self.columns],
            "time_scale": self.time_scale,
            "epoch": self.epoch,
            "quality_flags": dict(self.quality_flags),
            "uncertainty_fields": dict(self.uncertainty_fields),
            "transformations": [t.as_dict() for t in self.transformations],
            "splits": [s.as_dict() for s in self.splits],
        }

    @_equation("EQ-MEAS-OBS-005")
    @_source(
        "REF-NIST-FIPS-180-4",
        where="Section 6.2",
        review="locator_checked",
        relation="background",
    )
    def digest(self) -> str:
        """Return the SHA-256 digest of the canonical manifest.

        The digest covers every field, the split declarations included, so
        adding or amending a split yields a different digest.

        References:
            [REF-NIST-FIPS-180-4], [EQ-MEAS-OBS-005]. No mathematical
            equation is evaluated.

        """
        return sha256_digest(canonical_json(self.as_dict()))

    @_equation("EQ-MEAS-OBS-005")
    def to_json(self) -> str:
        """Return the canonical JSON text including the manifest digest.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        return canonical_json({**self.as_dict(), "manifest_digest": self.digest()})

    @classmethod
    @_equation("EQ-MEAS-OBS-005")
    @_source(
        "REF-NIST-FIPS-180-4",
        where="Section 6.2",
        review="locator_checked",
        relation="background",
        note="Locator read in the archived open-access copy (nvlpubs.nist.gov).",
    )
    def from_json(
        cls, text: str | bytes | Path, *, limits: ResourceLimits | None = None
    ) -> DatasetManifest:
        """Rebuild a manifest from canonical JSON, refusing a corrupted one.

        Args:
            text: JSON text, bytes or a path to a JSON file.
            limits: Resource limits for reading; defaults apply if ``None``.

        Returns:
            The manifest.

        Raises:
            ValueError: If the JSON is malformed, has repeated keys or values of
                the wrong type, the
                record kind or schema version is unknown (no migration is
                defined), keys are missing or unknown, a split digest is
                wrong, or the stored manifest digest differs from the
                recomputed one.

        References:
            [REF-NIST-FIPS-180-4, Section 6.2], [EQ-MEAS-OBS-005]. No mathematical
            equation is evaluated.

        """
        doc = load_json_limited(text, limits or ResourceLimits())
        if not isinstance(doc, Mapping):
            raise ValueError("a manifest document must be an object")
        if doc.get("kind") != MANIFEST_KIND:
            raise ValueError(f"document is not a {MANIFEST_KIND} record")
        version = doc.get("schema_version")
        if version != MANIFEST_SCHEMA_VERSION:
            raise ValueError(
                f"unknown manifest schema version {version!r}; no migration is defined"
            )
        d = _exact_keys(doc, (*_TOP_KEYS, "manifest_digest"), "manifest")
        stored = d.pop("manifest_digest")
        try:
            manifest = cls._from_parts(d)
        except (TypeError, AttributeError, KeyError) as error:
            raise ValueError(f"malformed manifest document: {error!r}") from None
        if stored != manifest.digest():
            raise ValueError("manifest digest does not match its content")
        return manifest

    @classmethod
    @_equation("EQ-MEAS-OBS-005")
    def _from_parts(cls, d: Mapping[str, Any]) -> DatasetManifest:
        """Build a manifest from the parsed top-level mapping.

        Args:
            d: The document without its digest, keys already checked.

        Returns:
            The manifest.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        return cls(
            d["dataset_id"],
            d["label"],
            SourceInfo(
                **_exact_keys(
                    d["source"],
                    ("institution", "product", "version", "locator", "retrieved"),
                    "source",
                )
            ),
            d["license_note"],
            tuple(
                RawFile(**_exact_keys(f, ("path", "size", "sha256"), "raw file entry"))
                for f in d["files"]
            ),
            d["parser"],
            d["parser_version"],
            d["data_schema_version"],
            tuple(ColumnSpec.from_dict(c) for c in d["columns"]),
            d["time_scale"],
            d["epoch"],
            d["quality_flags"],
            d["uncertainty_fields"],
            tuple(
                TransformationStep(
                    **_exact_keys(
                        t, ("step_id", "description", "parameters"), "transformation"
                    )
                )
                for t in d["transformations"]
            ),
            tuple(SplitDeclaration.from_dict(s) for s in d["splits"]),
        )

    @_equation("EQ-MEAS-OBS-005")
    def save(self, path: str | Path) -> Path:
        """Write the canonical JSON atomically (temporary file, then rename).

        Args:
            path: Destination; an existing file is replaced.

        Returns:
            The destination path.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        target = Path(path)
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_bytes(self.to_json().encode("utf-8"))
        os.replace(temporary, target)
        return target

    # --------------------------------------------------------------- checks

    @_source(
        "REF-NIST-FIPS-180-4",
        where="Section 6.2",
        review="locator_checked",
        relation="background",
    )
    def verify(
        self, root: str | Path, *, chunk_size: int = 1 << 20
    ) -> VerificationReport:
        """Recompute size and SHA-256 of every raw file and refuse a mismatch.

        A match shows that the bytes are those the manifest was written
        for; it does not show who produced them.

        Args:
            root: Data directory the file paths are relative to.
            chunk_size: Bytes per read when hashing.

        Returns:
            Counts of the files and bytes checked.

        Raises:
            ManifestVerificationError: If a file is missing, is not a
                regular file, resolves outside ``root``, or differs in size
                or hash; every problem found is listed.

        References:
            [REF-NIST-FIPS-180-4]. No mathematical equation is evaluated.

        """
        base = Path(root)
        problems: list[str] = []
        total = 0
        for entry in self.files:
            try:
                target = _resolve_under(base, entry.path)
            except ManifestVerificationError as error:
                problems.extend(error.problems)
                continue
            if not target.is_file():
                problems.append(f"{entry.path!r} is missing or not a regular file")
                continue
            size, digest = sha256_file(target, chunk_size=chunk_size)
            total += size
            if size != entry.size:
                problems.append(
                    f"{entry.path!r} has {size} bytes, manifest {entry.size}"
                )
            elif digest != entry.sha256:
                problems.append(f"{entry.path!r} hash differs from the manifest")
        if problems:
            raise ManifestVerificationError(problems)
        return VerificationReport(len(self.files), total, self.digest())

    @_equation("EQ-MEAS-QC-008")
    @_source(
        "REF-NIST-FIPS-180-4",
        where="Section 6.2",
        review="locator_checked",
        relation="background",
    )
    def read_verified(
        self,
        root: str | Path,
        path: str | None = None,
        *,
        limits: ResourceLimits | None = None,
    ) -> bytes:
        """Read one raw file and check it against the manifest in the same read.

        The bytes that are hashed are the bytes returned, so a file cannot
        change between the check and its use.

        Args:
            root: Data directory.
            path: Relative path of the entry; may be omitted when the
                manifest lists exactly one file.
            limits: Resource limits; only ``max_bytes`` is used.

        Returns:
            The file content.

        Raises:
            ValueError: If the path is not an entry of the manifest, or
                several files exist and no path is given.
            ResourceLimitError: If the file is larger than ``max_bytes``.
            ManifestVerificationError: If the file is missing, outside
                ``root``, or differs in size or hash.

        References:
            [REF-NIST-FIPS-180-4], [EQ-MEAS-QC-008]. No mathematical equation
            is evaluated.

        """
        if path is None:
            if len(self.files) != 1:
                raise ValueError("the manifest lists several files; name one")
            entry = self.files[0]
        else:
            matches = [f for f in self.files if f.path == path]
            if not matches:
                raise ValueError(f"{path!r} is not a file of the manifest")
            entry = matches[0]
        cap = (limits or ResourceLimits()).max_bytes
        target = _resolve_under(Path(root), entry.path)
        if not target.is_file():
            raise ManifestVerificationError(
                [f"{entry.path!r} is missing or not a regular file"]
            )
        with target.open("rb") as handle:
            raw = handle.read(cap + 1)
        if len(raw) > cap:
            raise ResourceLimitError(f"{entry.path!r} exceeds the {cap} byte limit")
        if len(raw) != entry.size:
            raise ManifestVerificationError(
                [f"{entry.path!r} has {len(raw)} bytes, manifest {entry.size}"]
            )
        if hashlib.sha256(raw).hexdigest() != entry.sha256:
            raise ManifestVerificationError(
                [f"{entry.path!r} hash differs from the manifest"]
            )
        return raw

    @_equation("EQ-MEAS-OBS-005")
    def check_schema(
        self, header: Sequence[str], units: Sequence[str] | None = None
    ) -> None:
        """Refuse a file whose columns or units differ from the declaration.

        Args:
            header: Column names found in the file, in order.
            units: Unit symbols found in the file (one per column), or
                ``None`` when the file carries no unit information.

        Raises:
            SchemaDriftError: If the set of columns, their order or a unit
                differs from the manifest.

        References:
            [EQ-MEAS-OBS-005]. No mathematical equation is evaluated.

        """
        declared = [c.name for c in self.columns]
        found = list(header)
        if found != declared:
            missing = sorted(set(declared) - set(found))
            extra = sorted(set(found) - set(declared))
            if missing or extra or len(found) != len(declared):
                raise SchemaDriftError(
                    f"columns differ: missing {missing}, unexpected {extra}"
                )
            raise SchemaDriftError(
                f"column order differs: expected {declared}, found {found}"
            )
        if units is not None:
            file_units = list(units)
            expected = [c.unit for c in self.columns]
            if file_units != expected:
                bad = [
                    f"{c.name}: file {u!r}, manifest {c.unit!r}"
                    for c, u in zip(self.columns, file_units, strict=False)
                    if u != c.unit
                ]
                raise SchemaDriftError(f"units differ: {bad or file_units}")

    # ------------------------------------------------------------ extension

    @_equation("EQ-MEAS-OBS-006")
    def with_split(self, declaration: SplitDeclaration) -> DatasetManifest:
        """Return a manifest that also holds a split declaration.

        Args:
            declaration: The split, to be registered before any fit.

        Returns:
            A new manifest (this one is unchanged) with a different digest.

        Raises:
            ValueError: If the split id is already declared or the unit
                column is not a column of the manifest.

        References:
            [EQ-MEAS-OBS-006]. No mathematical equation is evaluated.

        """
        return replace(self, splits=(*self.splits, declaration))

    @_source("REF-W3C-PROV-2013", where=None, relation="background")
    def with_transformation(self, step: TransformationStep) -> DatasetManifest:
        """Return a manifest with one more recorded transformation.

        Args:
            step: The step; its identifier must be new.

        Returns:
            A new manifest with a different digest.

        References:
            [REF-W3C-PROV-2013]. No mathematical equation is evaluated.

        """
        return replace(self, transformations=(*self.transformations, step))

    @_equation("EQ-MEAS-OBS-006")
    def split(self, split_id: str) -> SplitDeclaration:
        """Return a declared split.

        Args:
            split_id: Identifier of the split.

        Raises:
            ValueError: If no such split is declared.

        References:
            [EQ-MEAS-OBS-006]. No mathematical equation is evaluated.

        """
        for declaration in self.splits:
            if declaration.split_id == split_id:
                return declaration
        raise ValueError(f"no split {split_id!r} is declared in the manifest")

    @_equation("EQ-MEAS-QC-015")
    @_source("REF-W3C-PROV-2013", where=None, relation="background")
    def as_provenance_node(self, node_id: str | None = None) -> ProvenanceNode:
        """Return the manifest as a root ``data`` node of a provenance graph.

        Args:
            node_id: Node identifier; defaults to ``"dataset:<dataset_id>"``.

        Returns:
            A data node whose payload digest is the manifest digest, so any
            change to a raw hash, the parser version or a split changes the
            digest of every node derived from it.

        References:
            [REF-W3C-PROV-2013], [EQ-MEAS-QC-015]. No mathematical equation is
            evaluated.

        """
        return ProvenanceNode(
            node_id or f"dataset:{self.dataset_id}",
            "data",
            payload_digest=self.digest(),
        )


@_equation("EQ-MEAS-OBS-005")
@_source(
    "REF-NIST-FIPS-180-4",
    where="Section 6.2",
    review="locator_checked",
    relation="background",
)
@_scientific_method(
    "uncertis.derived_cache_key", operation="measurement.data.cache_key_derivation"
)
def derived_cache_key(
    manifest: DatasetManifest,
    config: Mapping[str, Any],
    *,
    root: str | Path | None = None,
    parse_format: Mapping[str, Any] | None = None,
) -> str:
    """Return the key of a derived cache entry.

    The key is the SHA-256 of the canonical JSON of the raw file hashes, the
    parser name and version, the data schema version, every column
    definition except its free-text description (name, type, unit, missing
    tokens, missing policy), the time scale and epoch, the digests of the
    registered splits, the optional text-format settings and the plain
    configuration, so changing a file, a parsing rule, a split or any
    configuration value changes the key. Descriptive text (licence note,
    quality-flag and uncertainty-field meanings, column descriptions,
    transformation history, source fields) is not part of the key.

    Args:
        manifest: The dataset manifest.
        config: Plain JSON configuration of the derivation.
        root: If given, the hashes are recomputed from the files in this
            directory instead of read from the manifest, so a changed file
            gives a new key even though the manifest was not edited.
        parse_format: Text-format settings that are not in the manifest
            (delimiter, decimal mark, units row, id and key columns), for
            example ``CsvFormat.as_dict()``; pass them when the derived
            data depend on how the file was read.

    Returns:
        ``"sha256:<hex>"``.

    Raises:
        ValueError: If the configuration is not finite plain JSON data.
        TypeError: If a configuration key is not text.
        ManifestVerificationError: If a file is missing or outside ``root``.

    References:
        [REF-NIST-FIPS-180-4], [EQ-MEAS-OBS-005]. No mathematical equation is
        evaluated.

    """
    if root is None:
        raw = [[f.path, f.sha256] for f in manifest.files]
    else:
        raw = []
        for f in manifest.files:
            target = _resolve_under(Path(root), f.path)
            if not target.is_file():
                raise ManifestVerificationError([f"{f.path!r} is missing"])
            raw.append([f.path, sha256_file(target)[1]])
    body = {
        "raw": sorted(raw),
        "parser": manifest.parser,
        "parser_version": manifest.parser_version,
        "data_schema_version": manifest.data_schema_version,
        "columns": [
            {k: v for k, v in c.as_dict().items() if k != "description"}
            for c in manifest.columns
        ],
        "time_scale": manifest.time_scale,
        "epoch": manifest.epoch,
        "splits": sorted(s.digest() for s in manifest.splits),
        "format": None if parse_format is None else dict(parse_format),
        "config": dict(config),
    }
    return sha256_digest(canonical_json(body))
