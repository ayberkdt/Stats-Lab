# ADR-0464: Remove the probstat name

- Status: Accepted (no backward-compatibility alias; format identifiers renamed)
- Date: 2026-12-05

## Context

ADR-0451 renamed the library from `probstat` to `uncertis` and kept two
things under the old name: a deprecated import alias (`src/probstat`, which
mapped every old dotted path to the module `uncertis.<rest>` through the
table `uncertis._moved.MOVED` of ADR-0452), and the text of the format
identifiers of saved records (`probstat.campaign/1` and others). The alias was
announced for removal in 0.30. Keeping it costs a second package in the
source tree, a 954-line path table that must follow every move, a test file,
a first-party entry in the import-sorting configuration, and the name itself
in documents and stored results. The repository is small enough now that the
old name has no users to protect, and it is cheaper to remove it before the
repository grows than after.

## Decision

1. The package `src/probstat`, the table `src/uncertis/_moved.py` (its only
   reader was the alias) and `tests/test_probstat_alias.py` are deleted. No
   test of the layout of ADR-0452 read the table. `import probstat` fails
   and old flat module paths do not resolve. The `known-first-party` entry
   `probstat` is removed from the ruff configuration.
2. Every format identifier that began with `probstat` begins with `uncertis`
   and is otherwise unchanged:
   - `probstat requirement report v1` becomes `uncertis requirement report v1`
     (`engineering.risk.lot.report`);
   - `probstat.measurement.dataset_csv`, `_tsv` and `_jsonl` become
     `uncertis.measurement.dataset_csv`, `_tsv` and `_jsonl`
     (`PARSER_CSV`, `PARSER_TSV`, `PARSER_JSONL`);
   - `probstat.campaign/1` becomes `uncertis.campaign/1` (`SCHEMA_VERSION` of
     `workflow.campaign`);
   - `probstat.campaign_data_report/1` becomes `uncertis.campaign_data_report/1`;
   - `probstat.laboratory-run/1` becomes `uncertis.laboratory-run/1`
     (`SCHEMA_VERSION` of `workflow.laboratory_runs`);
   - `probstat.UQStudy/1` becomes `uncertis.UQStudy/1`.
   The schema numbers stay at 1: the layout of each record is unchanged.
3. Files that carry an old identifier are no longer read. A campaign file and
   a laboratory-run file with the old `schema_version` or `schema` are
   refused by their loaders. A dataset manifest that declares one of the old
   parser names is no longer recognised as CSV, TSV or JSON Lines, so the
   reader falls back to the comma route as for any other parser name. A saved
   requirement report is a text and a digest; its text begins with the old
   header and its digest differs from the digest of the new text. Such
   records must be written again with this version.
4. `tools/build_presentation_data.py` read the version of the benchmark
   record from `uncertis_version` and, for records written before the rename,
   from `probstat_version`. The fallback is removed, and the stored records
   carry the new key (point 5).
5. The stored benchmark runs under `benchmarks/results` were produced under
   the old name. Only their labels are changed, so that no file names
   `probstat`; no number changes. The relabelled strings are:
   - the key `probstat_version` becomes `uncertis_version`
     (`quick.json`, `measurement-full.json`, `measurement-full-newer.json`,
     `measurement-quick.json`), and the key `probstat` of the package-version
     table of `case_b1_inverse_diffusion.json` becomes `uncertis`
     (value `0.27.0` unchanged);
   - dotted module paths such as `probstat.optimization.minimize_interior_point`
     name the current place of the same function
     (`uncertis.numerics.optimize.minimize_interior_point`), found with the
     table of ADR-0452 and checked by importing each target; the files are
     `case_b1_inverse_diffusion.json`, `case_b2_elastic_bar.json`,
     `case_b3_dynamic_calibration.json` and `quick.json`;
   - the variable name `PROBSTAT_DCC_SAMPLE` in two recorded messages of
     `measurement-full-newer.json` becomes `UNCERTIS_DCC_SAMPLE`, the name
     `benchmarks/measurement.py` reads;
   - the keys `src/probstat/linalg/dense.py` and `.../backend.py` of
     `source_sha256` in `dense_perf.json` name the current files
     `src/uncertis/numerics/linalg/dense.py` and `.../backend.py`. The two
     digests are those of the files as they were when the run was made and
     do not equal the digests of the files today;
   - the prose mentions of the library in `streaming_memory.json` and
     `quick.json` say `uncertis`.
   A script compared every number of each file before and after (same
   count, same values, same order) and the files differ only in the lines
   listed above.
6. Documents that named the old paths or identifiers are corrected: the
   parser names in `docs/foundations/engineering-infrastructure.md`, the
   header text in `docs/equation-registry.md` (the math reference page
   `docs/math-reference/engineering.risk.md` is regenerated from it), the
   sentence on the alias in `docs/architecture.md` and `README.md`, and the
   note in the history of one oracle entry of `docs/oracle-registry.json`,
   which now says that the library moved to domain subpackages under the name
   `uncertis`.
7. Historical decision records and earlier changelog entries are not edited.
   They describe the state at their date, including the alias that this
   record removes.

## Consequences

- One package name remains in the source tree, the documents and the stored
  results. The path table of ADR-0452 is gone; the moves stay documented in
  that record and in the changelog.
- Code that still imports `probstat` or an old flat path fails with
  `ModuleNotFoundError`. There is no deprecation period: the alias had no
  users outside this repository.
- Records saved before this change are not read (point 3). The pinned values
  below are the only tests that held an old identifier in a hashed input.
- Pinned values that changed, because the identifier is part of the hashed
  text:
  - `BASE_MANIFEST_DIGEST` in `tests/test_dataset_text_formats.py`: the
    manifest digest of the comma fixture holds the parser name.
    `sha256:6137878f...2fac` becomes `sha256:4e1c7386...d7da`.
  - `BASE_CACHE_KEY` (same file): the derived cache key holds the manifest
    digest. `sha256:35766711...4673` becomes `sha256:1eda3045...8e08`.
  - `BASE_DATASET_RECORD_SHA256` and `BASE_INGEST_PAYLOAD_SHA256` (same
    file): the digests of the `dataset` record and of the `ingest` payload of
    the campaign, which hold the manifest with its parser name.
    `35980e5b...49b7` becomes `96af624b...a4a5` and `065bf10a...0f98`
    becomes `3bc76015...9e68`.
  For each value the old figure was first reproduced from the old identifier
  with the same code and equalled the old pinned value, and then recomputed
  with the new identifier; only that input differs.
- The expected text of `tests/test_risk_conformity_lot.py` starts with the new
  header. Its digest is computed from the text in the test, not pinned.
- Other pinned digests (the golden digests of `test_hot_path_equivalence`,
  the parallel tests, the stored campaign digests) do not hold an identifier
  and are unchanged.
- The ruff import-sorting check no longer treats `probstat` as first-party.
  `formal/` imports it in its scripts and is outside this change; its
  migration is separate.

## Verification

- `git grep -n probstat` outside `formal/`, the formal-verification notes,
  the decision records and the changelog prints nothing.
- `ruff check .` with the pinned ruff (`>=0.6,<0.17`) and with 0.17: clean
  outside `formal/`; four import-order findings remain in `formal/scripts`,
  which still import `probstat` and are not part of this change. `mypy`: no
  issues in 1,052 source files (1,053 before; `_moved.py` is gone).
- `test_architecture`, `test_documentation_contract`, `test_api_reference`,
  `test_math_reference`, `test_oracle_registry`, `test_stability`, the
  edited tests, the campaign, study, benchmark-record and presentation tests,
  and the other tests that import the edited modules: 787 passed and 7
  skipped in the first run, with one failure, the pinned campaign digests
  (`BASE_DATASET_RECORD_SHA256`, `BASE_INGEST_PAYLOAD_SHA256`) that this
  record updates; `tests/test_dataset_text_formats.py` after the update: 63
  passed. A further 8 files that import the edited modules: 204 passed, 2
  skipped. The four edited test files also pass under Python 3.11: 196
  passed, 3 skipped.
- The full suites run separately.
