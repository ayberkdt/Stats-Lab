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
   refusal, an operating-system error included, is a `CampaignInputError`
   recorded as a `blocked` event, like the refusals of `ingest` (the state
   does not change and no observation is added; a call in a state that
   forbids ingestion raises `CampaignTransitionError` without an event, as
   `ingest` does):
   - the label must be one of `DATASET_LABELS`, and the manifest is rebuilt
     with `DatasetManifest.from_json(manifest.to_json())`, so every invariant
     of a stored manifest holds for the object that is ingested (a manifest
     changed after construction, for example to a label whose source fields
     are incomplete, or with a split that puts a unit in two parts, is
     refused with the message of that rule). A `real_data` or
     `reference_product` dataset is refused by a campaign declared `synthetic`
     and when `seed_label` is given (a seed label marks generated data);
   - an optional pinned `expected_digest` must equal the manifest digest. The
     record stores whether a digest was pinned (`expected_digest_pinned`), and
     the report shows it. Without a pin, a manifest that was rewritten to fit
     an edited file is accepted; the refusal of a manifest digest mismatch
     exists only when the caller supplies the digest from a record made in
     advance;
   - the text format must be commas, a decimal point and no units row, because
     the stored raw text is replayed by the unchanged indication reader on
     resume;
   - the declared columns must contain the indication columns and `schema`,
     `reference` and `indication` must be numeric with no missing-value token
     other than the empty cell (the indication reader knows only that one, so a
     token such as `-999` would be read as a number), `unit` text, and the
     declared units of `indication` and `reference` must equal the campaign's
     when it names them;
   - `manifest.verify(root)` recomputes size and hash of every raw file. An
     `OSError` raised here or in the two reads below (a permission error, a
     file that disappears) is a refusal. Its message holds the error type
     only: an `OSError` text carries the absolute file name, which would enter
     the hash-chained record, so nothing but the type and the published
     relative paths of the manifest reach the record, the report, its digest
     or the Markdown;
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
   count per part of each split, whether each split is reproduced by its seed,
   whether the manifest digest was pinned and the derived-cache key. The key is `derived_cache_key(manifest,
   {stage, campaign configuration hash, plan id, schema},
   parse_format=format)`, computed from the manifest hashes just verified.
2. **Resume.** `_replay` checks every event that holds `dataset`. The label
   is registered and equals the manifest's, a real or reference dataset is
   neither in a synthetic campaign nor given a seed label, the stored manifest
   rebuilds through `DatasetManifest.from_json` to the stored digest, the file
   entry names the stored hash, and the stored raw text has that hash. Every
   other field is then derived again from the stored manifest and text (the
   text is written under a temporary directory and read with the same
   `read_dataset_csv`), the campaign configuration hash, the plan id and the
   schema, and must equal the stored value: file size, text format, table
   digest, row count, row count per split part, whether each split is
   reproduced from its seed, transformation steps and derived-cache key; an
   extra key is a difference. `expected_digest_pinned` cannot be derived and
   is only required to be a boolean. What this detects: an edit that makes the
   dataset record disagree with its manifest or its raw text, including an
   edit of the raw text together with its own content hash. What it cannot
   detect: a consistent rewrite of the whole record (for example a manifest
   changed to another label or other split parts, its digest recomputed and
   the chain re-hashed). The chain is plain SHA-256, so the saved log is
   self-consistent, not authenticated; only a digest pinned outside the log
   would show such a rewrite. Events without `dataset` take no new code path.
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
   `created`, refusals included. The row counts of a dataset are summed over
   its batches (a manifest with two files ingested as two batches reports the
   rows of both), and the Markdown says when a split is not reproduced from
   its seed. `campaign_data_report_json` writes the
   deterministic JSON text and `campaign_data_report_markdown` a short
   Markdown rendering.
   The statement opens every report: it is a record of what was done, not a
   validation. A report states labels as recorded and never calls simulated
   or analytic-benchmark data real data: `real_data_claim.allowed` is true
   only when at least one batch exists, every batch is labelled `real_data`
   and records no seed label, and the campaign is not declared synthetic; `claim="real_data"` raises
   `DataClaimError` otherwise (reference products, raw-text batches and an
   empty campaign included) and lists every obstacle. The words "never
   reported as real data" are about the record as it stands: the label is the
   author's statement, and a consistent rewrite of the record (decision 2)
   would change it.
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
  (the checks are those of the manifest splits), and the consistency of splits
  across manifests and batches (two manifests with the same dataset id and
  split id but opposite parts are both ingested, and the report lists two
  datasets with contradictory splits; a test documents this). Pre-registration
  is evidenced only by a pinned `expected_digest`. `ExperimentCampaign.to_markdown`
  is unchanged and does not mention the dataset record; the data report is a
  separate document. A real-data report in the sense of the specification
  (citation, held-out results, residual diagnostics, uncertainty calibration,
  timing, scripts) needs more than this record and is not claimed.

## Verification evidence

Commands run in the worktree with `PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_campaign_manifest_ingest.py -q -p no:cacheprovider`:
  60 passed, 27 subtests passed (about 2.5 s of test
  time; interpreter start-up and package import take most of the wall time).
- Python 3.11.15 (`python -m unittest test_campaign_manifest_ingest`): 60 tests, OK.
- Bit identity of the raw-text route, two checks. (a) The test stores the
  SHA-256 of the canonical JSON of the plain `ingest` payload (without and with
  `seed_label`), produced by `workflow/campaign.py` as of commit fc630761
  (`git show fc630761:src/uncertis/workflow/campaign.py`, loaded as a separate
  module): `b7353b18...cc00` and `1ad481b2...ea1a`; the current module gives the
  same values and the payload has no `dataset` key. The payload holds text,
  integers and products of literals, so the digests do not depend on the C
  library. (b) When the base commit is available in the checkout, the test
  loads that copy and runs a full flow (feasibility to decision, with and
  without `seed_label`) in both modules: `to_json()`, `to_markdown()`,
  `evidence_sha256()` and `head_sha256` are equal, and a malformed raw-text
  file is refused with the same exception type, message and `blocked` reason.
  Continuous integration checks out one commit, so (b) skips there. A third
  check needs no git: stored literals of the three refusal messages (bad
  file, unknown plan, missing declared column), the `blocked` reasons and
  summaries, the event kinds and the ledger counts, all produced by the base
  module. `evidence_sha256()` is not hashed: the plan payload holds a
  correlation computed with `x ** 2`, which calls the C library's `pow`, and a
  digest of it could differ in the last bit on another platform.
- Mutation checks of the tests (each change reverted afterwards): without
  `manifest.verify` two refusal tests fail; without the resume check four
  tamper variants fail; without the label check two tests fail; without the
  split rebuild and row assignment the two split refusal tests fail. After the
  review fixes: without the missing-token rule three subtests fail; without
  the `OSError` catch around `verify` the system-error test errors; with the
  raw message in place of the error type the leak test fails; without the
  raw-text-versus-hash check the edited-raw-text test fails; without the
  seed-label rule, the re-derivation comparison or the rebuild of the
  manifest, the matching tests fail.
- `python tools/generate_api_reference.py` and `python tools/generate_api_signatures.py`
  after the review fixes: `docs/api-reference.md` and `docs/api-signatures.json`
  did not change (no public signature changed). One run of
  `python -m pytest tests/test_campaign_manifest_ingest.py tests/test_workflow_campaign.py tests/test_workflow_campaign_bayesian.py tests/test_dataset_manifest_ingestion.py tests/test_documentation_contract.py tests/test_architecture.py tests/test_stability.py tests/test_api_reference.py tests/test_release_evidence.py -q -p no:cacheprovider`:
  257 passed, 1 skipped (symbolic links), 173 subtests passed. Python 3.11.15
  `unittest` on the new file and `test_dataset_manifest_ingestion`: 110 tests
  OK (skipped=1). The first version of this change also passed the four
  laboratory test files (`test_measurement_reference_calibration_lab`,
  `test_hotfire_test_campaign_lab`, `test_lab_contract`,
  `test_real_data_case_studies`: 75 passed, 491 subtests); they were not
  rerun after the review fixes.
- `python -m ruff check` and `python -m ruff format --check` on the new module,
  `campaign.py`, `workflow/__init__.py` and the test file: all checks passed;
  `python -m mypy --strict` on `campaign_data.py` and `campaign.py`: no issues.
- `import uncertis` leaves numpy and scipy out of `sys.modules` (checked in a
  fresh interpreter: empty list). The test replaces `socket.socket` and
  `socket.create_connection` with a function that fails, and a complete
  ingestion and report run through it.
