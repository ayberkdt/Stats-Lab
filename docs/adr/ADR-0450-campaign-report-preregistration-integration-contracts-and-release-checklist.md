# ADR-0450: Campaign report, preregistration, integration contracts and release checklist

- Status: Accepted (one new experimental module; four documents; no existing function changes)
- Date: 2026-12-05

## Context

Documents 12 and 13 of the mathematical-infrastructure specification ask for
four things the repository only partly had (audit rows MR-13-01 "partial",
MR-12-09 "partial", MR-13-04 and MR-13-05 "not started"):

1. a common report for an integrated study, with a schema check;
2. a preregistration of statistical targets (hypothesis, estimator, sample
   size rule, stopping rule, decision rule) that is written and digested before
   the run, and a check that refuses a report whose preregistration is missing
   or changed;
3. a statement of what an external project may rely on, with a test that
   resolves every named API;
4. a staged release checklist and a handoff report template whose checkable
   lines are backed by a test or a command.

What exists, found by reading the code before writing any: the four
integrated cases (ADR-0433 to ADR-0436) each store a JSON result under
`benchmarks/results/` with the same field names (problem definition, units,
assumptions, derivative provider, backend, optimizer and linear solver
settings, model and mesh version, seed lineage, budgets, failure handling,
objective history, KKT or residual evidence, studies, validation plan,
unresolved findings, timings) but different value shapes: B3 stores `"1.0"`
as its schema version where the others store `1`; B3 stores `backend`,
`failure_handling` and `linear_solver_settings` as text and `validation_plan`
as a list where B1 and B2 store mappings; B4 stores six sections as text
(`derivative_provider`, `backend`, `linear_solver_settings`,
`model_and_mesh_version`, `failure_handling`, `validation_plan`) and has one
top-level key, `environment` (interpreter and platform), that the others do
not have. `foundations.evidence_records` has the
canonical JSON and SHA-256 helpers and the `ResultEvidence` record of one
result; it has no report of a whole study. `workflow.campaign.CampaignLedger`
(MR-13-02) is the cost and run ledger of an experiment campaign and is a
different object (it belongs to the `workflow` layer, above `foundations`,
and counts runs and costs); it is not duplicated and not imported. The
benchmark scripts under `benchmarks/` are not edited. The study reports of
`workflow` (`InverseStudy`, `UQStudy`; read from the module docstring of
`inverse_study.py`) run stages on one inverse or forward-UQ problem and write
a Markdown report of those stages; they carry no budgets, no optimizer or
residual evidence, no seed-lineage record of a whole campaign and no
preregistration, and the cases B2 (design) and B4 (budgeted design) are not
inverse or forward-UQ studies, so they cannot express the common report.
No library object checks a report against a preregistration. Several
benchmark scripts carry their own preregistered protocol and fingerprint
(`stochastic_calibration.protocol_fingerprint` returns a bare hex SHA-256 of
the preregistered numbers of that script and says that other constants are
pinned by the git commit instead; `mcmc_mlmc_calibration.py` fingerprints its
protocol block; `sequential_stopping.py` and
`adaptive_importance_calibration.py` also name preregistered protocols and
were not read in detail). The record of this ADR is a second convention
(`sha256:` over the canonical JSON of a prose record with its parameters); it
does not replace those fingerprints, they do not convert into it, and a
script that wants its protocol checked against a report would write a
`Preregistration` and cite its digest.

## Decision

1. **Module.** `uncertis.foundations.campaign_report` (experimental, exported
   from `uncertis.foundations`): `CampaignReport`, `Preregistration`,
   `PreregistrationCheck`, `CampaignReportError`, `PreregistrationError`,
   `validate_campaign_report`, `check_preregistration`,
   `campaign_report_from_stored`, `load_stored_campaign_report`, and the
   constants `CAMPAIGN_REPORT_KIND`, `CAMPAIGN_REPORT_VERSION`,
   `CAMPAIGN_REPORT_REQUIRED_SECTIONS`. It reuses `canonical_json` and
   `sha256_digest` of `evidence_records` (EQ-MEAS-OBS-005); no second
   serializer. No new equation record: nothing mathematical is computed.
2. **Report.** One frozen record with the sections of document 13 part A
   (problem definition, units, assumptions, derivative provider, backend,
   optimizer and linear solver settings, model and mesh version, seed lineage,
   budgets, failure handling, objective history, residual evidence, validation
   plan, unresolved findings), the study data and timings, plus `provenance`,
   `extra`, `source` (label, digest, schema version and wrapped sections of the
   stored data), `claims_statistical_target`, `preregistration_digest` and
   `run_started_at`. Provenance: the document asks for a provenance manifest
   and for reuse of dataset manifests and release evidence. The record has a
   `provenance` mapping (interpreter and platform from the stored file where it
   has them: only B4 does; the commit and the digests of a release-evidence
   manifest or of dataset manifests can be passed by the caller), but the
   adapter does not read `tools/release_evidence.py` output or dataset
   manifests, and none of the stored results holds a commit: **open**, not
   covered. Mapping sections are normalized to plain data (tuples become
   lists, NaN and infinity are refused); text stored where a mapping is wanted
   is wrapped as `{"description": text}` and a list as `{"items": list}` by the
   adapter, and each wrapped section is recorded in
   `source["wrapped_sections"]` with its original shape. A stored top-level key
   outside the schema is never dropped (`environment` goes to `provenance`,
   anything else to `extra`). The stored schema version is kept as text and is
   not normalized. Every other stored value is carried unchanged; the test
   checks that the key set of each stored file is fully accounted for and
   compares every value by its canonical text (so `1` and `1.0` differ).
   `validate_campaign_report` agrees with the constructor: it lists unknown
   keys, wrong types (the flag, `profile`, `source`), an unparsable
   `run_started_at`, an empty seed lineage, non-finite data, a malformed
   digest, a target without a digest and a cited digest without a run start,
   and finally runs the constructor, so a document it accepts is rebuilt by
   `from_json`.
   `to_markdown` writes the short sections out and summarizes `studies` and
   `objective_history` by key and size (the data is in the JSON).
3. **Adapter.** `campaign_report_from_stored(stored, source_label=...)` and
   `load_stored_campaign_report(path)` build the report from the stored JSON of
   a study; `kkt_or_residual_evidence` is the stored name of `residual_evidence`.
   A stored document that lacks a section is refused, not completed. The
   `source.digest` is the digest of the canonical JSON of the parsed document,
   not of the file bytes, so it does not depend on the line endings of the
   checkout. A stored study has no preregistration and claims no statistical
   target.
4. **Preregistration.** `Preregistration` holds the hypothesis, estimator,
   sample size rule, stopping rule and decision rule as text with a non-blank
   character, a `parameters` mapping, and `registered_at` (ISO 8601 with an
   offset, supplied by the caller: the library reads no clock). Document 12
   section 7 asks for the statistic, the confidence or miscoverage level, the
   sample size, and the replication and seed sets to be fixed in advance: the
   statistic is `estimator`; `parameters` must carry the seed set (`seeds`, a
   nonempty list of integers) and the level (`level`, strictly between 0 and
   1); the sample size and replication counts are named in `sample_size_rule`
   and may be repeated in `parameters`, but their values are not checked (a
   convention, not enforced). All text is stored exactly as written, so any
   change, whitespace included, changes the digest (SHA-256 of the canonical
   JSON). `CampaignReport.with_preregistration(record, run_started_at=...)`
   sets the digest, the flag and the run start. `check_preregistration(report, record)` refuses
   (`PreregistrationError`): a claimed target with no digest; a cited digest
   with no record; a record that hashes to another digest; a record offered to a
   report that does not cite one; a report with no `run_started_at`; a record
   registered after `run_started_at` (compared as instants, so offsets are
   handled). The rule is exact and has no skipped path: a report that claims a
   target or cites a digest must carry `run_started_at` (the constructor, the
   validator and the checker all require it), so the order is always compared
   when a digest is cited, and `PreregistrationCheck.time_order_checked` says
   so. Limit, stated: a digest shows that a text is unchanged, not when it was
   written; the order rests on the two time stamps the caller supplies. The record does
   not compute a power or precision calculation: `sample_size_rule` is text and
   its justification is the author's.
5. **Integration contracts** (`docs/research/math-infrastructure-release/integration-contracts.md`).
   Ground rules (no dependency on a domain project; each API has the label of
   the stability registry, listed in a table that a test compares with
   `package_stability`: some names are stable, most are experimental; domain
   verification is separate), a table of
   what a downstream project supplies and which API accepts it, seven relied-on
   behaviours each with a named test class, a section on the report and the
   preregistration, an executable example with a dummy two-state model and an
   external solver (gradient by hand `(1/5, 0)`), and what is not relied on. The
   contract test resolves every name of the form `uncertis.<...>` in the
   document, runs the example, checks that every "Contract test: X" names a
   class of the test module, and tests each relied-on behaviour.
6. **Release checklist** (`release-checklist.md`): gates G0 to G5 of document
   13, 29 lines, each backed by `test: <path>`, `command: <command>` or
   `file: <path>`; a short list of declarations that no test can hold is kept
   apart. The test checks that every line names a backing, that each file and
   test exists, and that each command starts with `python` and names a script
   or module whose file arguments exist; it does not run the commands (a full
   test run or a wheel build is a gate step, recorded by the person who signs it).
   The negative case works on a temporary copy of the listed files: deleting a
   script, a test file or a listed file makes the check fail.
7. **Handoff template** (`handoff-report-template.md`): the sections of
   document 13 part E, a Result column convention, and the matrix MI-01 to
   MI-58 with the status vocabulary `pass`, `fail`, `skip`, `not implemented`.
   The test compares the matrix ids with the ledger's fixture table.
8. **Registration.** `foundations.campaign_report` is registered experimental
   in `MODULE_STABILITY`; the names are exported from `uncertis.foundations`;
   `docs/api-reference.md` and `docs/api-signatures.json` are regenerated.

## Consequences

- A study can be audited from one JSON document; the four existing cases are
  converted without editing their scripts. The adapter normalizes only shapes;
  a later change of a case's stored layout fails the adapter test, which is
  intended.
- The report records what a study said. It does not decide that a result is
  correct, and `claims_statistical_target` is a declaration: a study that makes
  a statistical claim and does not set it is not caught by the library.
- The report omits what the stored files do not hold (commit, release-evidence
  and dataset-manifest digests): see "Report" above.
- The conversion of a stored result keeps the whole `studies` data, so a report
  is large (25 KB to 143 KB of canonical JSON for B1 to B4).
- The checklist checks that its backing exists, not that the backing passes.
  A gate is passed by running the listed commands; the checklist is a record
  format, not a CI job.
- Out of scope: running the commands in the checklist from a test, a power or
  precision calculator for the sample size rule, signing a preregistration with
  a key, a Markdown-to-JSON reader, and any change to `benchmarks/`.

## Verification evidence

Commands run at the repository root (base 9d3ca1af) with
`src` and `tests` on the module search path (`PYTHONPATH`).

- `python -m pytest tests/test_campaign_report.py`: 67 tests passing (37 subtests;
  Python 3.12, and 67 under the 3.11 interpreter with `unittest`); about 20 seconds.
  Fixtures: B1 to B4 stored results convert to reports that pass the schema check,
  round trip through canonical JSON with equal digest, account for every stored key
  (values compared by canonical text, B4 `environment` in `provenance`, wrapped sections
  recorded: B3 four, B4 six), and record a source digest equal to a `hashlib` digest of
  the canonical text of the stored data; a preregistration with a changed word or number,
  a missing or unsupplied record, a record registered after the run start (including the
  stored B4 report with a record dated 2030), a report with no run start, a stripped
  digest, or without seeds or level is refused; the known-answer digest uses a literal
  document; the validator and the constructor agree on eight malformed documents; every
  `uncertis.` name of the contract document resolves, its stability table equals the
  registry, and the example gives the hand gradient `(1/5, 0)`, value `1/10`, state
  `(2/5, 1/5)`; the contract behaviours include GMRES, provider sources and the KKT
  fields recomputed from the returned point (converged and `max_iterations` runs); the
  checklist and the template are checked against the tree.
- Negative controls (kept out of the commit), each a textual change to a copy of
  `src/` with the test module run against the copy; all killed: digest comparison
  skipped, time-order comparison skipped, stored-name rename dropped,
  record-not-supplied accepted, source digest over partial data, constructor
  target-without-digest check removed, checker run-start requirement removed, adapter
  dropping unknown keys, wrapped sections not recorded, validator ignoring unknown
  keys, constructor accepting an empty seed lineage, constructor accepting a cited
  digest with no run start. An earlier survivor (the checker's own refusal of a claimed
  target with no digest, unreachable behind the constructor) is killed by a test that
  strips the digest from a built report.
- `python -m ruff check .`, `ruff format --check` on the two Python files and
  `python -m mypy --strict` on the module: clean. `tests/test_documentation_contract.py`,
  `tests/test_stability.py` and `tests/test_api_reference.py`: passing.
- `python tools/generate_api_signatures.py --check`, `python tools/generate_sbom.py --check`
  and `python tools/release_evidence.py --out-dir <dir>`: exit status 0.
