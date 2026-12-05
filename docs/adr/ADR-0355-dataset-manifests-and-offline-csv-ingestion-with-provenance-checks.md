# ADR-0355: Dataset manifests and offline CSV ingestion with provenance checks

- Status: Accepted (experimental APIs)
- Date: 2026-12-04

## Context

`measurement.data.records` reads indication files, `measurement.data.datasets` holds
channel metadata, `measurement.data.provenance` links data, transformation and
result nodes by content digest, `core.evidence_records` defines the
canonical JSON and SHA-256 helpers and `ObservationBatch`, and
`measurement.data.limits` bounds what an untrusted file may cost. What was missing
is a record of the *raw files themselves*: nothing stated which bytes a dataset
consisted of, nothing refused a file that had changed since a fit, a unit or
column drift went unnoticed unless the reader happened to fail, and splits
were chosen at fit time, not registered before it.

This change adds that record and a reader for it. It is infrastructure: no
equation is evaluated and no published method is implemented, so no equation
record is added. The hash used is SHA-256 ([REF-NIST-FIPS-180-4]); it is an
integrity check of bytes against a manifest, not a proof of who produced them
and not a statement about calibration or traceability.

## Decision

1. **`measurement.data.dataset_manifest`** (standard library only):
   - `DatasetManifest`, frozen, with dataset id, a label from
     `DATASET_LABELS` (`real_data`, `reference_product`, `simulated`,
     `analytic_benchmark`), `SourceInfo` (institution, product, version,
     locator, retrieval date), a licence note, `RawFile` entries (relative
     path, size, SHA-256), parser name and version, a data-schema version,
     `ColumnSpec` entries (dtype, registered unit, missing tokens, missing
     policy), time scale and epoch, quality-flag meanings, uncertainty-field
     meanings, `TransformationStep` history and `SplitDeclaration` entries.
     A `real_data` or `reference_product` manifest must name institution,
     product, locator and retrieval date; nothing is filled in by the library.
   - Canonical JSON (the existing `canonical_json`: sorted keys, no
     whitespace, no `NaN`, no infinity) with schema version 1 and the
     manifest digest. `from_json` reads through `load_json_limited`
     (resource limits, no repeated keys, no `NaN`), refuses an unknown record
     kind or schema version (no migration is defined), missing or unknown
     keys, a wrong split-part digest and a wrong manifest digest. `save`
     writes through a temporary file and `os.replace`.
   - `verify(root)` recomputes size and hash of every raw file, lists all
     mismatches in one `ManifestVerificationError` (missing file, size, hash,
     path resolving outside the root, for example through a symbolic link).
     File paths are validated at construction: no `..`, `.` or empty
     segment, no leading slash, no drive letter or any colon, no backslash,
     no NUL, no segment with a leading or trailing space or a trailing dot
     (Windows rewrites them) and no Windows device name; path distinctness is
     checked ignoring case. `retrieved` must match `YYYY-MM-DD` exactly.
     `from_json` turns wrong container types into `ValueError`. `read_verified` reads a file once and checks size and hash on the
     bytes it returns, so the reader parses exactly the bytes that were
     hashed.
   - `check_schema(header, units)` raises `SchemaDriftError` for a changed
     column set, a changed order or a changed unit.
   - `derived_cache_key(manifest, config, root=None)` is the SHA-256 of the
     canonical JSON of the sorted `(path, hash)` pairs, parser name and
     version, data-schema version, every column definition except its description
     (name, type, unit, missing tokens, missing policy), time scale, epoch, the
     digests of the registered splits, optional text-format settings
     (`parse_format`, for example `CsvFormat.as_dict()`; the format is not part
     of the manifest, so the caller passes it) and the plain configuration.
     With `root` the hashes are recomputed from the files, so a changed file
     gives a new key even though the manifest text was not edited. Descriptive
     text (licence note, flag and uncertainty-field meanings, column
     descriptions, transformation history, source fields) is not part of the
     key.
   - `as_provenance_node()` returns a root `data` node of the existing
     `ProvenanceGraph` whose payload digest is the manifest digest; no second
     ledger is introduced.
2. **`measurement.data.dataset_csv`**: `read_dataset_csv(manifest, root, path,
   format=CsvFormat(...), limits, on_invalid, on_duplicate)`. Explicit
   delimiter, decimal mark (`.` or `,`; with a decimal comma a cell with a
   point is invalid, thousands separators are never guessed), optional units
   row (compared with the manifest), id column and key columns. Cells are
   typed by the manifest: `float` (ASCII decimal syntax only, finite), `int`,
   `text`. A cell whose stripped text is one of the declared missing tokens is
   `missing`, kept distinct from `0` and from `invalid`; a column may forbid
   missing values. Invalid cells and malformed rows are refused (default) or
   reported with record number, column and text; a malformed row is dropped
   and counted. Repeated ids and repeated keys (for example repeated
   timestamps) are compared by parsed value (`1` and `01`, `100` and `100.0`
   are repeats) and reported as `DuplicateGroup` or refused. An integer cell
   over Python's digit limit and a nonzero number that underflows to zero are
   invalid cells. `to_observation_batch` refuses a table from which malformed
   rows were dropped. Nothing is
   imputed, converted, sorted or interpolated. `IngestTable.content_digest`
   depends on row order, `order_free_digest` does not (rows are identified by
   their id). `to_observation_batch` returns a numeric column as the existing
   `ObservationBatch` (missing becomes `None`, never zero; a column with
   invalid cells or repeated row ids is refused), with the declared unit and
   provenance ids.
   The existing `measurement.data.limits.read_csv_rows_limited` gained an optional
   keyword `delimiter` (default `","`), so the reader reuses its byte, row,
   column and field limits instead of a second parser; every existing call
   behaves as before.
3. **`measurement.data.dataset_splits`**: `plan_unit_split` cuts distinct
   independent units (a day, an instrument, an arc) into named parts. Units
   are ordered by `derive_seed(root, stage, unit)` through `SeedLineage`
   ([EQ-MEAS-OBS-006]), ties by name, so the result depends on the root seed,
   the stage and the unit names only, not on row order, platform hashing or
   input order. Sizes use largest-remainder rounding in exact `Fraction`
   arithmetic on the decimal text of the fractions (the fractions must sum to
   exactly one in decimal; a part that would get no unit is refused). The
   `SplitDeclaration` (units per part, a digest per part, root seed, stage,
   fractions) is added to the manifest with `with_split`, which returns a new
   manifest with a new digest; a split id cannot be declared twice, so an
   amendment is a new declaration and a new manifest digest.
   `verify_split_plan` recomputes the plan from a declaration and refuses one
   that was edited and re-hashed. `assign_rows` maps table rows to parts and
   refuses a unit that the declaration does not contain.
4. **Exports.** All new public names are exported from `uncertis.measurement`
   (experimental package; no stability-table change). Layers: the three modules
   import only `core` and `measurement` modules.
5. **Not changed.** `workflow.ExperimentCampaign.ingest` still stores raw CSV
   text in its ledger and does not take a manifest; wiring a manifest digest
   into a campaign event would change the ledger format and is left for a
   separate decision. `measurement.data.records.read_indications_csv` is unchanged.

## Consequences

- A fit can state the manifest digest of the bytes it used, a changed file or
  schema is refused before parsing, and splits are fixed in a digested record
  before any fit.
- Coverage is deliberately narrow. Not covered: compressed or archive files
  (a path is a plain file; no decompression, so no decompression-size guard);
  HDF5, NetCDF, Parquet, CDF and FITS adapters; downloading, retrieval
  commands, an offline flag and atomic download; a content-addressed raw cache;
  time-scale or frame conversion; unit conversion (units are declared and
  compared, not converted); covariance of ingested values; blocked-bootstrap
  uncertainty and leakage checks beyond "no unit in two parts"; hooking the
  manifest into `ExperimentCampaign`; authenticity (signatures). The reader
  counts record numbers, so with quoted newlines inside cells a record number
  is not a physical line number.
- A file may be up to `ResourceLimits.max_bytes` (16 MB by default) and is read
  fully into memory; there is no chunked reader.
- A manifest stores the unit lists of a split in clear text, so a very large
  number of units makes the manifest large.
- During development a Python 3.11 run caught a `MappingProxyType` used as a
  dataclass default (accepted by 3.12, refused by 3.11 as an unhashable
  default); the defaults are now `default_factory` values.

Left as they are after review (not defects of the stated scope): a row with a
missing id gets `row-<n>`, which can collide with a real id (the invalid cell
is reported); `assign_rows` does not compare the manifest digest or require
every declared unit to occur; `verify` does not catch an `OSError` from
reading; `save` uses a fixed temporary name without `fsync`; the root check
resolves the path before opening it, so a directory swapped for a link in
between is not re-checked (byte integrity is unaffected); a one-column file
reads an empty cell as a blank line (a malformed row); header cells are
compared unstripped; `read_csv_rows_limited` does not validate `delimiter`.

## Verification evidence

Commands run in the worktree with `PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_dataset_manifest_ingestion.py -q -p no:cacheprovider`:
  42 passed, 1 skipped (the symbolic-link test, which needs a privilege that
  the Windows account lacks), 34 subtests passed.
- The same module in a `python:3.12-slim` container (Linux), run with
  `python -m unittest test_dataset_manifest_ingestion`: 43 tests OK, none
  skipped, so the symbolic-link refusal is exercised there.
- Python 3.11.15 (`python -m unittest test_dataset_manifest_ingestion`): 43
  tests, OK (skipped=1, the same link test).
- `python -m pytest tests/test_documentation_contract.py tests/test_architecture.py tests/test_stability.py tests/test_api_reference.py -q -p no:cacheprovider`
  (after `python tools/generate_api_reference.py`): 16 passed.
- `python -m pytest tests/test_measurement_datasets_monitors.py tests/test_measurement_records.py tests/test_dataset_manifest_ingestion.py -q -p no:cacheprovider`:
  109 passed, 1 skipped, 34 subtests passed (the two older files cover the
  changed `read_csv_rows_limited`).
- `python -m ruff check` and `python -m ruff format --check` on the three new
  modules, `limits.py` and the test file: all checks passed, 5 files
  already formatted. `python -m mypy --strict` on the three new modules: no issues.
- `import uncertis` does not import numpy or scipy (checked in a fresh
  interpreter: the list of such modules in `sys.modules` was empty).

What the tests check, against independent routes: file hashes and sizes
against `hashlib` computed in the test; the canonical text and the manifest
digest recomputed with `json.dumps(sort_keys=True, separators=(",", ":"))`
and `hashlib`; split part sizes against exact `Fraction` largest-remainder
arithmetic for five (n, fractions) cases; the order of units against
`sorted(units, key=derive_seed(root, stage, unit))`; the part digests against
`hashlib`; parsed values against the numbers written by the test. Fixtures are
synthetic CSV files of 1 to 120 rows written to a temporary directory.
