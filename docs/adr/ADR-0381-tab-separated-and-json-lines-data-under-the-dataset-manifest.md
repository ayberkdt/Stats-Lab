# ADR-0381: Tab-separated and JSON Lines data under the dataset manifest

- Status: Accepted (experimental APIs)
- Date: 2026-12-04

## Context

ADR-0355 added the dataset manifest (`measurement.DatasetManifest`: raw-file
size and SHA-256, columns with type, unit and missing tokens, label,
transformation steps, pre-registered splits), the offline reader
`read_dataset_csv` with its `IngestTable`, and `derived_cache_key`. ADR-0372
connected it to `ExperimentCampaign.ingest_manifest`, which stores the raw
text in the `ingest` event and replays it on resume through the comma-text
indication reader. Both accept comma-separated text only.

A search of the repository before this change (`git grep -n -i "jsonl\|json
lines\|tsv\|tab-separated" -- src`) found one related piece:
`measurement.data.limits.load_jsonl_limited` (resource-limited JSON Lines parsing
into values, with no columns, no types, no manifest and no `IngestTable`). It
is reused here. The CSV reader already accepts any one-character delimiter, so
a tab needs no second parser.

This is infrastructure: no equation is evaluated and no published method is
implemented. No new equation record or reference key was added; the existing
records [EQ-MEAS-OBS-005] (canonical digest) and [EQ-MEAS-QC-008] (resource
limits for untrusted files) cover it, and the `Code:` line of the second was
extended. The hash is SHA-256 ([REF-NIST-FIPS-180-4]) and is an integrity
check, not authenticity.

## Decision

1. **Tab-separated text is the CSV route with a tab.**
   `CsvFormat.tsv(units_row=False, id_column="", key_columns=())` returns
   `CsvFormat("\t", ".", ...)`. It is read by `read_dataset_csv`, so the quoting
   rules of the `csv` module apply (a cell may be quoted and then hold a tab or
   a comma), a decimal point is used, the header, units row, missing tokens,
   cell parser, identifier and duplicate rules are those of the CSV route, and
   the record number is the CSV record number (1 is the header).

2. **JSON Lines has its own front end and the shared back end.**
   `read_dataset_jsonl(manifest, root, path=None, *, format=None, limits=None,
   on_invalid="refuse", on_duplicate="report")` and
   `JsonlFormat(units_line=False, id_column="", key_columns=())`. The raw bytes
   are checked against the manifest by `read_verified` exactly as for CSV (size
   and SHA-256 on the bytes that are parsed). `read_dataset_csv` was split into
   a front end that turns the bytes into records and one shared function that
   parses cells, assigns row identifiers, finds duplicates and builds the
   `IngestTable`; the CSV front end and the JSON Lines front end both call it.
   The CSV results are unchanged (see the stored literals below). The rules:
   - A line is one JSON object. Lines are split at line feeds only (a carriage
     return before the line feed is dropped), blank lines are skipped, and
     `record` is the physical line number (blank lines count in the numbering).
     There is no header; the keys of an object have no order and the columns
     follow the manifest.
   - **Types are checked.** `float` needs a JSON number, `int` a JSON integer
     literal (a literal with a point or an exponent is refused even if it has an
     integral value), `text` a JSON string. `null` is a missing value whatever
     the missing tokens are, and is an invalid cell in a column whose
     `missing_policy` is `"refuse"`. A string in a numeric column is a type
     mismatch unless it is one of the column's missing tokens. `true`, `false`,
     arrays and objects are never accepted. A number in a text column is refused.
     A string with an unpaired surrogate is refused (it cannot be encoded).
   - **Numbers are read from their literal text.** `load_json_limited` got an
     optional `numbers_as_text=False` argument; with `True` every number is
     returned as `JsonNumberText`, a `str` subclass holding the literal, so the
     same range rules as the CSV cell parser apply (`1e999` is an invalid cell
     "number out of range", `1e-999` is "a nonzero number underflows to zero", a
     5000-digit integer is "integer has too many digits").
   - **`NaN` and infinity.** The JSON parser refuses the constants `NaN`,
     `Infinity` and `-Infinity` (existing behaviour of `load_json_limited`), so
     a line that contains one is a malformed line. No format admits a non-finite
     value: the CSV cell parser rejects `nan` and `inf` as "not a decimal
     number". A missing value is `null` or a declared token, never a number.
   - **Malformed lines are refused by line number whatever the policy**: invalid
     JSON, a value that is not an object, a repeated key in an object (existing
     check of `load_json_limited`), a non-finite constant. This is the analogue
     of a CSV file that does not parse (`csv.Error`), which is also always
     refused. Resource limits raise `ResourceLimitError` with the line number.
   - **Keys.** Every declared column must be present in every object (write
     `null` for a missing value). An object with absent keys is a malformed row,
     handled like a CSV row with the wrong number of cells: refused under
     `on_invalid="refuse"`, dropped, counted in `rejected_rows` and listed as
     `<row>` under `"report"`. A key the manifest does not declare is refused
     under `"refuse"`; under `"report"` it is listed in `invalid` with its line
     number and column name and the row is kept without it. The manifest has no
     setting for unknown keys, so the policy is the existing `on_invalid`
     argument.
   - **Units.** JSON Lines has no unit convention. `JsonlFormat(units_line=True)`
     says that the first non-blank line is an object that maps every declared
     column name to its unit symbol (a JSON string); it is compared with the
     manifest by `check_schema` like the CSV units row (`SchemaDriftError` on a
     different set of columns or a different unit). This is a convention of this
     library, not part of JSON Lines.
   - **Byte order mark.** The CSV route removes a leading BOM after the hash is
     checked (it does not refuse it; the existing test `test_windows_newlines_and_bom`
     checks this). JSON Lines does the same, and the tab-separated route
     inherits it.
   - An empty file (no non-blank line) is refused, as an empty CSV file is; a
     file with only a units line is a table with no rows.

3. **The format is declared in the manifest, in its `parser` field.** The
   field is part of the manifest digest and of every derived-cache key, and the
   manifest has no other free field that is hashed and means "reader".
   `measurement.PARSER_CSV = "probstat.measurement.dataset_csv"` (the name used
   by existing manifests), `PARSER_TSV = "probstat.measurement.dataset_tsv"`
   and `PARSER_JSONL = "probstat.measurement.dataset_jsonl"`.
   `read_dataset_table(manifest, root, path=None, *, format=None, ...)` is the
   one entry point: with no `format` the declared parser picks the reader, with
   one it must agree with the declaration. `DatasetFormatError` (a `ValueError`)
   refuses a tab or JSON Lines read of a manifest that does not declare it and a
   comma read of a manifest that declares tabs or JSON Lines. A manifest whose
   parser is any other text keeps being read as comma text, so every existing
   manifest and campaign record is unaffected. `read_dataset_csv` keeps
   reading any manifest that declares comma text or no format (it never looked
   at the parser); it refuses, with `DatasetFormatError`, a manifest that
   declares JSON Lines, and one that declares tabs when the delimiter is not a
   tab. `read_dataset_jsonl` is new and has no such compatibility reason, so it
   requires the declaration itself: a manifest whose parser is anything but
   `PARSER_JSONL` is refused. `PARSER_*` and `DatasetFormatError` are defined in
   `dataset_csv` (the lowest module) and re-exported.

4. **Digests, columns, splits, cache keys.** The `IngestTable`, its
   `content_digest` and `order_free_digest` (which hash row identifiers, values
   and states, not file positions), `to_observation_batch`, `assign_rows` and
   `derived_cache_key` are the existing ones. For the same table written in the
   three formats the table digests are equal and the raw-file hashes differ
   (different bytes), so the derived-cache key differs (it holds the raw hashes,
   the parser, and the `parse_format` dictionary); this is stated, not a defect.
   `JsonlFormat.as_dict()` has a `kind` entry that `CsvFormat.as_dict()` does
   not, so the two cannot be confused and the CSV dictionary (and every key made
   from it) is unchanged.

5. **The campaign accepts the new formats through the manifest, with one
   conversion and no second ingestion path.** `ingest_manifest` and
   `prepare_manifest_batch` read the file with `read_dataset_table`; the
   default format is the one the manifest declares (with `record_id` as the
   row identifier). The `ingest` event stores the raw file text as received
   under the existing key `raw_csv` (its name is historical) and hashes it; the
   dataset record stores the format under the existing key `csv_format`
   (`CsvFormat` dictionary, or the `JsonlFormat` dictionary with `kind`). The
   indication reader reads comma text, so for a tab-separated or JSON Lines file
   `measurement.indication_csv_text(raw, manifest, fmt)` writes the same cells
   as comma text (a function of the bytes, the manifest and the format only: for
   tabs, the rows are re-written with commas and quoting; for JSON Lines, a header
   of the manifest's column names, `null` as the empty cell, a number as its
   literal, a string as itself), and the unchanged `_ingest_text` and
   `_apply_ingest` parse that text. The same function is called on resume
   (`campaign_data.indication_text`), after `check_dataset_record` has read the
   stored text again with `read_dataset_table` and re-derived every field.
   `indication_csv_text` does what its name says for every delimited format
   (comma, tab, semicolon): the text is split by the CSV parser, a byte order
   mark and a units row are dropped, and the rows are written with commas and
   line feeds; a decimal comma is refused. The campaign calls it only for
   tab-separated text and JSON Lines and parses comma files as received. The
   record is replayed (applied and resumed) under the default resource limits,
   which the stored record does not name, so `prepare_manifest_batch` reads a
   tab-separated or JSON Lines file once more under `ResourceLimits()` and
   refuses it before anything is committed if it does not pass (JSON allows
   any amount of white space inside an object, so such a file is easy to
   write: without this check, an ingest under raised limits committed an event
   that could be neither applied nor resumed). A comma file over the default
   limits has the same problem at the base commit; it is left as it was, to
   keep the comma route bit-identical. For
   comma text and for raw text without a manifest the stored text is parsed as
   before. A units row or units line, a decimal comma and a delimiter other than
   a comma or a tab are refused, as the CSV route refuses a units row and a
   decimal comma. The campaign data report's not-covered statement now names the
   three formats; this changes the text of the report and so its
   `report_sha256` for every campaign, comma campaigns included (the not-covered
   line and the digest are the only differences against the base). A user who
   pinned a report digest must re-pin it; the ingest event, the dataset record
   and the campaign record are unchanged.

6. **Refusals.** A format not declared in the manifest (`format: ...`
   in a campaign, `DatasetFormatError` in the reader); a malformed line (named
   by line number); a type or unit mismatch; duplicate keys in an object; a
   hash or size mismatch (`ManifestVerificationError`); resource limits.

7. **A defect found and repaired in the existing JSON Lines loader.**
   `load_jsonl_limited` split text with `str.splitlines`, which also ends a
   line at U+0085, U+2028 and U+2029. These three may stand unescaped inside a
   JSON string, so a valid line such as `{"a":"x\u2028y"}` (with the
   character itself, not the escape) was refused as an unterminated string.
   Minimal reproducer on commit 88d0ac61, where `\u2028` is the single
   character U+2028:
   `load_jsonl_limited('{"a":"x\u2028y"}\n', ResourceLimits())` raises
   `ValueError: line 1: Unterminated string starting at: line 1 column 6 (char 5)`;
   U+0085 and U+2029 fail the same way. The loader (through its helper
   `_lines`) now splits at a line feed, a carriage return with or without a
   line feed, a vertical tab, a form feed and U+001C to U+001E, and not at
   U+0085, U+2028 or U+2029. The characters it still splits on are control
   characters that JSON does not allow unescaped inside a string (a form feed
   inside a string is invalid JSON), so splitting on them cannot break a valid
   line, and every input the base accepted still parses to the same values;
   only inputs that the base refused now parse (the three characters inside a
   string). A lone carriage return still ends a line, so a file with CR-only
   line ends reads, with line numbers. Regression tests fail on the base and
   pass now. The new reader uses the same helper.

## Consequences

- One manifest contract for three text formats; a user changes the declared
  parser and the format object, nothing else.
- Public names (experimental, in `uncertis.measurement`): `JsonlFormat`,
  `read_dataset_jsonl`, `jsonl_cell_rows`, `read_dataset_table`,
  `indication_csv_text`, `declared_text_format`, `format_kind`,
  `text_format_from_dict`, `DatasetFormatError`, `PARSER_CSV`, `PARSER_TSV`,
  `PARSER_JSONL`, `JsonNumberText`; new keyword `numbers_as_text` of
  `load_json_limited`; classmethod `CsvFormat.tsv`.
- A test of ADR-0372 that replaced `campaign_data.read_dataset_csv` with a
  failing or changing function now replaces `campaign_data.read_dataset_table`
  (five lines of `tests/test_campaign_manifest_ingest.py`); what they check is
  unchanged.
- The CSV route is bit-identical (stored literals below).
- A campaign that replays a JSON Lines record re-parses the file twice more
  than a comma record (verification and conversion); files are bounded by the
  resource limits.
- Not covered: binary formats (Parquet, HDF5, NetCDF), compressed files,
  downloads, a units row or units line in a campaign, a decimal comma in a
  campaign, JSON arrays of rows (a single JSON document), nested values (every
  cell is a scalar), and the byte-level equality of a table written in two
  formats (only the table is equal). Tab-separated text follows the quoting
  rules of the `csv` module, not the IANA text/tab-separated-values
  specification (which has no quoting); a file that contains a double quote at
  the start of a cell must be read with that in mind.
- The record of the campaign names the raw text key `raw_csv` for a file that
  is not CSV; renaming it would change every stored campaign record.

## Verification evidence

Commands run at the repository root (base 88d0ac61) with
`PYTHONPATH="src;tests"`.

- Stored literals of the comma route were produced by the modules of commit
  88d0ac61 (a source archive of that commit imported in place of the working
  source) and are asserted in the tests: for a four-row file read with
  `CsvFormat(id_column="id", key_columns=("day",))`, `content_digest`
  `sha256:4741a7e9...eaaed9`, `order_free_digest` `sha256:46e4b2b3...ee89`,
  `derived_cache_key` `sha256:35766711...4673`; for the campaign fixture of
  ADR-0372, the SHA-256 of the canonical JSON of the `dataset` record
  `35980e5b...9b7e` and of the whole `ingest` payload `065bf10a...0f98`. The
  working source gave the same values (the two scripts printed identical
  output).
- `python -m pytest tests/test_documentation_contract.py
  tests/test_architecture.py tests/test_stability.py tests/test_api_reference.py
  tests/test_math_reference.py tests/test_measurement_protocols.py
  tests/test_dataset_text_formats.py tests/test_campaign_manifest_ingest.py
  tests/test_dataset_manifest_ingestion.py -q -p no:cacheprovider`: 235
  passed, 1 skipped (symbolic links), 7893 subtests passed. The new file has 63
  tests. Python 3.11.15 (`python -m unittest test_dataset_text_formats
  test_campaign_manifest_ingest test_dataset_manifest_ingestion`): 173 tests,
  OK (1 skipped).
- The existing tests of the comma route
  (`tests/test_dataset_manifest_ingestion.py`,
  `tests/test_campaign_manifest_ingest.py`,
  `tests/test_measurement_datasets_monitors.py`) pass.
- The regression test `test_jsonl_loader_splits_on_line_feeds_only` fails on
  the base source (`ValueError: line 1: Unterminated string ...`, shown above)
  and passes on the working source.
