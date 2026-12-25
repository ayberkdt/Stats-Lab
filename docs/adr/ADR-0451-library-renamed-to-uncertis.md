# ADR-0451: Library renamed to uncertis

- Status: Accepted (package and distribution renamed; a deprecated alias keeps the old name importable)
- Date: 2026-12-05

## Context

The library started as a probability and statistics package, and its import
name `probstat` and distribution name `probstat-library` say so. It now spans
six areas: computational mathematics, probability and statistics, uncertainty
quantification, inverse problems, measurement science and engineering
optimization. The owner chose the new name `uncertis` for all of them. The
name was free on the Python Package Index on the date above (the JSON endpoint
`https://pypi.org/pypi/uncertis/json` answered 404).

At the time of the rename the package had 36 subpackages and 947 modules
under `src/probstat`, and 2,065 tracked files outside the exclusions of
decision 3 named it 16,121 times (import
statements, documentation, generated references, citation keys of the form
`REF-PROBSTAT-*`, environment variables such as `PROBSTAT_SLOW`).

## Decision

1. The import package is `uncertis` (`src/uncertis`) and the distribution is
   `uncertis`. Subpackage and module names are unchanged by this record.
2. The rename is mechanical and complete: every tracked UTF-8 text file had
   `probstat-library`, `probstat_library`, `PROBSTAT`, `Probstat` and
   `probstat` replaced by the matching form of `uncertis`, in that order.
   Citation keys become `REF-UNCERTIS-*` and environment variables
   `UNCERTIS_*`. Both names have eight letters, so no line length changed.
3. Three areas and one kind of string are excluded and keep the old name:
   - `formal/` and `docs/research/formal-verification/` are maintained on a
     separate line of work; their scripts keep running through the alias of
     decision 4.
   - `benchmarks/results/` holds stored result records; they are evidence of
     past runs and are not rewritten. Their `probstat_version` field records
     the name under which they were produced, and
     `tools/build_presentation_data.py` reads either key.
   - File-format identifiers written into saved records stay byte for byte:
     the schema names `probstat.campaign/1`, `probstat.campaign_data_report/1`,
     `probstat.laboratory-run/1` and `probstat.UQStudy/1`, the dataset parser
     names `probstat.measurement.dataset_csv`, `probstat.measurement.dataset_tsv`
     and `probstat.measurement.dataset_jsonl`, and the requirement report
     header `probstat requirement report v1`. They name a format, not a
     module; a campaign or laboratory record saved before the rename still
     loads, and the digests that include an identifier (the campaign
     configuration, the dataset manifest, the requirement report) are
     unchanged. (The first pass of the rename changed them; the full test
     suite caught it through the stored digests of `test_dataset_text_formats`
     and `test_risk_conformity_lot`, and they were restored.)
4. A deprecated alias package `probstat` ships for two minor releases (until
   0.30). It installs one meta-path finder at the front of `sys.meta_path`
   that answers every `probstat.<rest>` name with the already imported module
   `uncertis.<rest>`: the old and new names refer to one module object, no
   module is executed twice, and a name with no `uncertis` counterpart raises
   `ModuleNotFoundError`. Importing `probstat` warns once with
   `DeprecationWarning`. Tests: `test_probstat_alias.AliasIdentityTests`,
   `AliasWarningTests`.
5. Earlier decision records, the changelog and the guides were rewritten with
   the new name like every other file, so the names they quote can be imported
   as written. The old name of a module is the same text with `probstat` in
   place of `uncertis`.

## Consequences

- `pip install uncertis` and `import uncertis` replace `probstat-library` and
  `import probstat`. Code that still imports `probstat` keeps working with a
  warning until 0.30.
- On the date of this record the repository was still hosted at
  `github.com/ayberkdt/Stats-Lab`. It was renamed to
  `github.com/ayberkdt/uncertis` in December 2026. The project URLs, the
  links of the README and of the presentation, and the links of ADR-0096 and
  ADR-0099 now name the new address; GitHub redirects the old one. Three names
  keep the old form because other files and tools refer to them: the Lean
  library `StatsLabFormal`, the figure-set files
  `docs/figures/stats-lab*.seti.json`, and the archived plan in
  `docs/research/measurement-roadmap/`.
- Phase 2 of the restructuring (domain subpackages and lazy loading) is a
  separate decision; the alias finder is the single place where old module
  paths will be mapped to new ones.

## Verification

- `ruff check .`: clean. `mypy src/uncertis`: no issues in 947 source files.
- `test_architecture`, `test_documentation_contract`, `test_release_evidence`
  and `test_math_infra_contracts`: 137 tests, OK.
- The built wheel holds 948 files under `uncertis/` and the alias
  `probstat/__init__.py`; installed in a clean environment,
  `tools/smoke_test_wheel.py` imported 946 modules and passed.
  `tools/generate_sbom.py --check` passed.
