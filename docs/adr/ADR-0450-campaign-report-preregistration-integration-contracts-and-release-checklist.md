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
as its schema version where the others store `1`, and stores `backend`,
`failure_handling`, `linear_solver_settings` and `validation_plan` as text or
lists where B1 and B2 store mappings. `foundations.evidence_records` has the
canonical JSON and SHA-256 helpers and the `ResultEvidence` record of one
result; it has no report of a whole study. `workflow.campaign.CampaignLedger`
(MR-13-02) is the cost and run ledger of an experiment campaign and is a
different object (it belongs to the `workflow` layer, above `foundations`,
and counts runs and costs); it is not duplicated and not imported. The
benchmark scripts under `benchmarks/` are not edited. No preregistration
object exists: `benchmarks/mcmc_mlmc_calibration.py` fingerprints its own
protocol block inside the script, and no module checks a report against it.

## Decision

1. **Module.** `probstat.foundations.campaign_report` (experimental, exported
   from `probstat.foundations`): `CampaignReport`, `Preregistration`,
   `PreregistrationCheck`, `CampaignReportError`, `PreregistrationError`,
   `validate_campaign_report`, `check_preregistration`,
   `campaign_report_from_stored`, `load_stored_campaign_report`, and the
   constants `CAMPAIGN_REPORT_KIND`, `CAMPAIGN_REPORT_VERSION`,
   `CAMPAIGN_REPORT_REQUIRED_SECTIONS`. It reuses `canonical_json` and
   `sha256_digest` of `evidence_records` (EQ-MEAS-OBS-005); no second
   serializer. No new equation record: nothing mathematical is computed.
2. **Report.** One frozen record with the sections of document 13 (the names
   above), plus `source` (label, digest and schema version of the stored data),
   `claims_statistical_target`, `preregistration_digest` and `run_started_at`.
   Mapping sections are normalized to plain data (tuples become lists, NaN and
   infinity are refused); text stored where a mapping is wanted is wrapped as
   `{"description": text}` and a list as `{"items": list}` by the adapter, and
   nothing else is changed, so every stored number reaches the report
   unchanged (the test compares the sections with the stored file read by
   `json`). `validate_campaign_report` lists every problem of a document (kind,
   version, missing or mis-shaped section, empty seed lineage, non-finite data,
   malformed digest, a target without a digest) without building the record.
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
   sample size rule, stopping rule and decision rule as nonempty text, a
   `parameters` mapping for the numbers and seed sets the rules cite, and
   `registered_at` (ISO 8601 with an offset, supplied by the caller: the library
   reads no clock). Its digest is the SHA-256 of its canonical JSON, so changing
   any word or number changes it. `CampaignReport.with_preregistration` sets the
   digest and the flag. `check_preregistration(report, record)` refuses
   (`PreregistrationError`): a claimed target with no digest; a cited digest
   with no record; a record that hashes to another digest; a record offered to a
   report that does not cite one; a record registered after
   `run_started_at` (compared as instants, so offsets are handled). Limit,
   stated: a digest shows that a text is unchanged, not when it was written;
   the order rests on the two time stamps the caller supplies. The record does
   not compute a power or precision calculation: `sample_size_rule` is text and
   its justification is the author's.
5. **Integration contracts** (`docs/research/math-infrastructure-release/integration-contracts.md`).
   Ground rules (no dependency on a domain project; experimental names may
   change with a recorded change; domain verification is separate), a table of
   what a downstream project supplies and which API accepts it, seven relied-on
   behaviours each with a named test class, a section on the report and the
   preregistration, an executable example with a dummy two-state model and an
   external solver (gradient by hand `(1/5, 0)`), and what is not relied on. The
   contract test resolves every name of the form `probstat.<...>` in the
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
   in `MODULE_STABILITY`; the names are exported from `probstat.foundations`;
   `docs/api-reference.md` and `docs/api-signatures.json` are regenerated.

## Consequences

- A study can be audited from one JSON document; the four existing cases are
  converted without editing their scripts. The adapter normalizes only shapes;
  a later change of a case's stored layout fails the adapter test, which is
  intended.
- The report records what a study said. It does not decide that a result is
  correct, and `claims_statistical_target` is a declaration: a study that makes
  a statistical claim and does not set it is not caught by the library.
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
`PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_campaign_report.py`: 53 tests passing (22 subtests; Python 3.12 and the 3.11 interpreter);
  the file runs in about 20 seconds. Fixtures:
  B1 to B4 stored results convert to reports that pass the schema check, round
  trip through canonical JSON with equal digest, carry every stored section
  unchanged (read independently with `json`), and record a source digest that
  equals a `hashlib` digest of the canonical text of the stored data; a report
  with a changed hypothesis, a changed number inside `parameters`, a missing or
  unsupplied record, a record registered after the run start or a stripped
  digest is refused; every `probstat.` name of the contract document resolves
  and the example gives the hand gradient `(1/5, 0)` with value `1/10` and
  state `(2/5, 1/5)`; the checklist and the template are checked against the
  tree.
- Negative controls (kept out of the commit), each run by applying a textual
  change to a copy of `src/` and running the test module against the copy: the
  digest comparison skipped, the time-order test skipped, the stored-name
  rename dropped, the record-not-supplied refusal replaced by acceptance, the
  source digest taken over partial data, and the constructor check of a target
  without a digest removed each fail at least one test. A first run of the
  mutant that removes the checker's own "claims a target and cites no digest"
  refusal survived, because the constructor refuses the same case first; a
  test that strips the digest from a built report was added and kills it.
- `python -m ruff check .`, `ruff format --check` on the two Python files and
  `python -m mypy --strict` on the module: clean.
- `python tools/generate_api_signatures.py --check`, `python tools/generate_sbom.py --check`
  and `python tools/release_evidence.py --out-dir <dir>`: exit status 0.
