# ADR-0372: Manifest-checked campaign ingestion and a campaign data report

- Status: Accepted (experimental APIs)
- Date: 2026-12-04

## Context

ADR-0355 added `measurement.DatasetManifest` (raw-file size and SHA-256,
columns with units, label, transformation steps, pre-registered splits),
`read_dataset_csv` and `derived_cache_key`, and left them outside the
campaign: `ExperimentCampaign.ingest` takes raw CSV text, stores it in the
`ingest` event and replays it through `read_indications_csv` on resume, so a
campaign could not say which bytes it had used, under which label, or which
split had been registered. A search of `workflow/campaign.py` for
`DatasetManifest`, `manifest` and `derived_cache_key` found no match before
this change.

This ADR connects the two without a second ledger. It is infrastructure: no
equation is evaluated and no published method is implemented, so no equation
record or reference key was added. The hash is SHA-256 ([REF-NIST-FIPS-180-4])
and is an integrity check, not authenticity.

## Decision

1. **`ExperimentCampaign.ingest_manifest(manifest, root, *, plan_id, schema,
   path=None, format=None, limits=None, expected_digest=None,
   actual_cost=None, seed_label="")`.** The checks run in this order and every
   refusal is a `CampaignInputError` recorded as a `blocked` event, like the
   refusals of `ingest` (the state does not change and no observation is
   added; a call in a state that forbids ingestion raises
   `CampaignTransitionError` without an event, as `ingest` does):
   - the label must be one of `DATASET_LABELS` (a manifest object whose label
     was removed or replaced after construction is refused, and a `real_data`
     or `reference_product` dataset is refused by a campaign declared
     `synthetic`);
   - an optional pinned `expected_digest` must equal the manifest digest;
   - the text format must be commas, a decimal point and no units row, because
     the stored raw text is replayed by the unchanged indication reader on
     resume;
   - the declared columns must contain the indication columns and `schema`,
     `reference` and `indication` must be numeric, `unit` text, and the
     declared units of `indication` and `reference` must equal the campaign's
     when it names them;
   - `manifest.verify(root)` recomputes size and hash of every raw file;
   - the file is read once with `read_verified` (hash checked on the bytes
     that are returned) and once more through `read_dataset_csv` (header
     against the declared schema, invalid cells and repeated ids refused,
     missing cells kept distinct from zero). The second verified read is the
     re-check at read time: a file changed after `verify`, or between the two
     reads, is refused;
   - every `unit` cell must equal the declared unit of the indication column;
   - every declared split is rebuilt with `SplitDeclaration.from_dict` (which
     refuses a unit in two parts and a wrong part digest) and every row is
     assigned with `assign_rows` (which refuses a unit that the declaration
     does not contain). `verify_split_plan` is run for the report only: a
     disjoint split that was not produced by `plan_unit_split` is ingested and
     flagged `reproduced_from_seed: false`, since reproducibility from the
     planner is not leakage.
   The decoded bytes then go through the same `_ingest_text` core as `ingest`
   (plan checks, indication reader, roles, cost, hash chain). The `ingest`
   event gets one more key, `dataset`: the manifest as plain data and its
   digest, the label, file path, size and SHA-256, the text format, a digest
   of the parsed table, the row count, the transformation steps, the row
   count per part of each split, whether each split is reproduced by its seed
   and the derived-cache key. The key is `derived_cache_key(manifest,
   {stage, campaign configuration hash, plan id, schema},
   parse_format=format)`, computed from the manifest hashes just verified.
2. **Resume.** `_replay` checks every event that holds `dataset`: the label
   is registered and equals the manifest's, the stored manifest rebuilds
   through `DatasetManifest.from_json` to the stored digest, the file entry
   names the stored hash, and the stored raw text has that hash. A record
   edited and re-hashed along the chain is refused with
   `CampaignIntegrityError`. Events without `dataset` take no new code path.
3. **`ingest` is unchanged.** Its body moved into the private `_ingest_text`
   with a `dataset` argument; `ingest` calls it with `dataset=None`, which adds
   no key to the payload. See the verification section for how this was
   tested.
4. **`workflow.campaign_data`** (new module, experimental): `campaign_data_report(campaign,
   *, claim="as_recorded")` reads only the campaign record (events and
   configuration, no file) and returns a JSON-safe mapping with the keys
   `schema`, `statement`, `campaign`, `overall_label`, `real_data_claim`,
   `datasets`, `batches`, `analysis_steps`, `not_covered` and `report_sha256`.
   `datasets` has one entry per manifest digest (source, licence note, files,
   parser and schema versions, columns, time scale, epoch, flag and
   uncertainty-field meanings, transformation steps, split declarations with
   part digests and row counts, batch ids and derived-cache keys); `batches`
   has one entry per ingestion, including raw-text batches, which are labelled
   `unlabelled` with no manifest; `analysis_steps` lists every event after
   `created`, refusals included. `campaign_data_report_json` writes the
   deterministic JSON text and `campaign_data_report_markdown` a short
   Markdown rendering.
   The statement opens every report: it is a record of what was done, not a
   validation. A report states labels as recorded and never calls simulated
   or analytic-benchmark data real data: `real_data_claim.allowed` is true
   only when at least one batch exists, every batch is labelled `real_data`
   and the campaign is not declared synthetic; `claim="real_data"` raises
   `DataClaimError` otherwise (reference products, raw-text batches and an
   empty campaign included) and lists every obstacle.
5. **Exports.** `workflow` exports `campaign_data_report`,
   `campaign_data_report_json`, `campaign_data_report_markdown`,
   `DataClaimError`, `ManifestIngestError` and
   `CAMPAIGN_DATA_REPORT_SCHEMA`. `workflow.campaign_data` must be registered
   as experimental (the package is provisional); that file is outside this
   work package and is listed for integration. Layers: the new module imports
   `foundations` and `measurement`; `campaign.py` imports the new module.

## Consequences

- A campaign can state the manifest digest, label, file hash, transformation
  steps and split row counts of every ingested file, a file that differs from
  the manifest is refused before any observation is added, and the report
  states the label of every dataset and refuses the real-data claim for
  anything else.
- A BOM at the start of a file is accepted by `read_dataset_csv` but refused by
  the unchanged indication reader (missing required columns), so such a file
  is refused by the campaign.
- The `ingest` event of a manifest batch is larger: it holds the manifest
  (including the unit lists of its splits) next to the raw text.
- The derived-cache key is computed for the campaign's own ingestion
  (configuration hash, plan id, schema). It is recorded and reported; nothing
  in the campaign yet reads a cache.
- Not covered: file formats other than comma-separated text with a decimal
  point and no units row (HDF5, NetCDF, Parquet, CDF, FITS, other delimiters,
  decimal commas), compressed files, downloads and an offline flag, a
  content-addressed raw cache, unit and time-scale conversion, authenticity of
  the source, blocked-bootstrap uncertainty, and a leakage check between the
  campaign's calibration and validation roles and the declared split parts
  (the checks are those of the manifest splits). `ExperimentCampaign.to_markdown`
  is unchanged and does not mention the dataset record; the data report is a
  separate document. A real-data report in the sense of the specification
  (citation, held-out results, residual diagnostics, uncertainty calibration,
  timing, scripts) needs more than this record and is not claimed.

## Verification evidence

Commands run in the worktree with `PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_campaign_manifest_ingest.py -q -p no:cacheprovider`:
  45 passed, 8 subtests passed (about 2 s of test time; the interpreter start-up
  and package import on this machine take about 13 s of the wall time).
- Python 3.11.15 (`python -m unittest test_campaign_manifest_ingest`): 45 tests,
  OK.
- Bit identity of the raw-text route, two checks. (a) The test stores the
  SHA-256 of the canonical JSON of the plain `ingest` payload (without and with
  `seed_label`), produced by `workflow/campaign.py` as of commit fc630761
  (`git show fc630761:src/probstat/workflow/campaign.py`, loaded as a separate
  module): `b7353b18...cc00` and `1ad481b2...ea1a`; the current module gives the
  same values and the payload has no `dataset` key. The payload holds text,
  integers and products of literals, so the digests do not depend on the C
  library. (b) When the base commit is available in the checkout, the test
  loads that copy and runs a full flow (feasibility to decision, with and
  without `seed_label`) in both modules: `to_json()`, `to_markdown()`,
  `evidence_sha256()` and `head_sha256` are equal, and a malformed raw-text
  file is refused with the same exception type, message and `blocked` reason.
- Mutation checks of the tests (each change reverted afterwards): without
  `manifest.verify` two refusal tests fail; without the resume check four
  tamper variants fail; without the label check two tests fail; without the
  split check the split tests fail.
- `python tools/generate_api_reference.py` and `python tools/generate_api_signatures.py`,
  then `python -m pytest tests/test_documentation_contract.py tests/test_architecture.py tests/test_stability.py tests/test_api_reference.py tests/test_release_evidence.py -q -p no:cacheprovider`:
  81 passed, 89 subtests passed.
- Existing campaign and manifest tests with the change:
  `tests/test_workflow_campaign.py tests/test_workflow_campaign_bayesian.py tests/test_dataset_manifest_ingestion.py`:
  116 passed, 1 skipped (symbolic links), 57 subtests; `tests/test_measurement_reference_calibration_lab.py
  tests/test_hotfire_test_campaign_lab.py tests/test_lab_contract.py tests/test_real_data_case_studies.py`:
  75 passed, 491 subtests.
- `python -m ruff check` and `python -m ruff format --check` on the new module,
  `campaign.py`, `workflow/__init__.py` and the test file: all checks passed;
  `python -m mypy --strict` on `campaign_data.py` and `campaign.py`: no issues.
- `import probstat` leaves numpy and scipy out of `sys.modules` (checked in a
  fresh interpreter: empty list). The test replaces `socket.socket` and
  `socket.create_connection` with a function that fails, and a complete
  ingestion and report run through it.
