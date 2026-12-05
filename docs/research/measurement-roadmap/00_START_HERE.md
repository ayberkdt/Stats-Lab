# Stats-Lab — integrated measurement science and experimental research expansion

**Execution contract for a coding agent | version 3, 2026-12-02 | proposed roadmap, not implemented code**

Repository: https://github.com/ayberkdt/Stats-Lab . Audited reference: `d6513315fb02cd89e92cb7ba90927c6d9eb70625`. Rebase this plan against the actual checkout; never assume HEAD still equals the reference. The target is the `uncertis` library, not a separate application. The prompt language is English to make implementation instructions and documentation consistent with the repository. Turkish orientation is provided in `README_TR.md`.

## Mission

Turn Stats-Lab into an integrated scientific experiment framework: define a physical question and a measurand; choose feasible experimental conditions, instrumentation, calibration and sampling; register a prospective protocol; ingest real measurements; assess measurement capability and data quality; propagate all uncertainty (including shared, dynamic and model-form components); infer physical quantities; validate on independent evidence; decide against requirements and choose the next experiment. The same observation model must be used for design, synthetic simulation, likelihood and prediction. Support both a simple benchtop experiment and a multichannel aerospace research campaign. Do not present toy physical models as operationally qualified systems.

## Execution procedure

1. Read all files before making code changes. Run the roadmap gate of 17 (`tools/verify_refs.py --offline`, `tools/compute_fixtures.py`, `tools/check_roadmap.py`) from the roadmap directory and keep its output; it proves that the numbers and citations you are about to implement are consistent. Inspect `CONTRIBUTING.md`, `pyproject.toml`, `tests/test_architecture.py`, the registry, bibliography, CI and generators. Execute task 01's gap audit. Record the actual base SHA and baseline test status.
2. Follow the layer map and dependency layout in `01_ARCHITECTURE_AND_AUDIT.md` (sections B0 and B); finish a coherent vertical slice first, then broaden. Make small commits per deliverable, each with implementation, tests, source evidence and documentation. Do not merge an enormous unreviewable diff or add names only to satisfy a coverage table.
3. Maintain `docs/research/measurement-expansion-progress.md` with one row per work package: status (`verified`, `partial`, `deferred`, `blocked`), API, formula IDs, sources read, exact verification commands/results, failure cases, evidence paths and open questions. Mark verified only after implementation and tests actually pass. Record negative results. Keep unrelated changes intact.
4. For each work package: inspect existing equivalents; write failing acceptance tests; implement the smallest correct reusable abstraction; add independent numerical oracles and failure tests; run targeted suites; update citations and documentation using the repository's actual generators; then commit. If sources cannot be accessed, use an independently derived, explicitly scoped method and mark source verification incomplete; do not invent bibliographic metadata, numbers, equations or standards claims.
5. Run the final gate in `17_VALIDATION_RELEASE.md`; record all failures, skips and timing. If a dependency, dataset or long run is unavailable, report it and continue with safe independent tasks. Do not weaken tolerances or delete tests to get green CI. No fake TODO implementations, placeholders returning canned values, generated synthetic data presented as real, or hardcoded results in runnable examples.

## Deliverables and scope

| File | Work package | Priority |
|---|---|---|
| 01 | Audit, architecture, contracts, reuse | P0 |
| 02 | Measurands, units, scale types, records, source graph | P0 |
| 03 | GUM, vector/implicit/functional uncertainty | P0 |
| 04 | Instruments and observation chains | P0 |
| 05 | Calibration, errors-in-variables and detection capability | P0 |
| 06 | MSA, agreement, proficiency testing, reliability and generalizability | P0 (A-D), P1 (E-G) |
| 07 | Classical DOE and randomization | P0 |
| 08 | Power, precision, assurance, stopping | P0 |
| 09 | Data ingestion, QC, provenance (CSV/JSON core; HDF5/NetCDF/Parquet adapters P2) | P0 |
| 10 | Dynamic metrology and signal processing | P1 |
| 11 | Fusion, inference and identifiability | P1 |
| 12 | Measurement-aware optimal design | P1 |
| 13 | Scientific interpretation and validation | P1 |
| 14 | Conformity, decision risk and value of information | P1 |
| 15 | Traceability graph and recalibration (P1); PTB DCC XML I/O and signatures (P2) | P1 |
| 16 | Workflow and aerospace end-to-end laboratories | P1 |
| 17 | Testing, benchmarks, documentation and release | All |
| 18 | Research extensions and honest novelty protocol | P2 |
| 19 | Reference ledger and external verification targets (generated from `data/references.json`) | All |
| 20 | Oracle fixtures: numbers for every acceptance test (generated from `data/fixtures.json`) | All |
| 21 | Traceability matrix: work packages, sources, fixtures, benchmarks (generated) | All |
| 22 | Glossary: VIM and JCGM 106 terms with entry numbers and Turkish working equivalents (generated) | All |

P0 = foundation required for the first vertical slice. P1 = required for the full target; develop in increments and preserve explicit unsupported states. P2 = research only after baseline validation. Do not mistake breadth for completion. If a feature cannot be delivered honestly, record the exact gap and a next atomic task.

## Non-negotiables

- Settle the package topology first (01, section B0) in ADR-0146. The layer map in `tests/test_architecture.py` is binding: a module may import only the same or a lower layer, and the import graph must stay acyclic. Reserve ADR-0146 to ADR-0165 for this roadmap and assign them to work packages 01 to 18 in the order of the table above, keeping the last two as spares, so parallel work packages do not collide on numbers (ADR-0134, 0137 and 0138 stay reserved by ADR-0132).
- Every number in a repository acceptance test comes from a fixture in 20, carries the fixture ID in the test name, and uses the tolerance rule of 20. A fixture whose note describes a trap must have a test that exercises the trap.
- Repository prose describes methods, sources and evidence only. Do not copy roadmap preparation wording (preparation dates, agent or session language, this file's task numbering) into docs, docstrings, ledgers or commit messages.
- Preserve existing public API, seed semantics and default results except documented bug fixes or explicitly versioned changes. Add migration tests. No unnecessary dependencies: core standard-library only, optional backends behind explicit extras with capability and equivalence tests; no network in normal runtime or CI tests.
- Follow layer/import rules; new packages are proposed, not mandatory. Reuse existing `uq`, `inverse`, `measurement.design`, `stats.inference`, `numerics.linalg`, `inverse.filtering`, `engineering.risk`, `methodlab`, `workflow`, `stats.timeseries` and `uq.surrogates`. Do not create duplicate algorithms or inconsistent probability semantics.
- Keep true physical state, measurand definition, indication, correction, model discrepancy, measurement error, population variation and numerical error separate. Type A/B describes the method of evaluating uncertainty, not random/systematic causes. Accuracy is qualitative, not a numerical uncertainty synonym. Calibration is not adjustment; verification is not validation. No instrument certificate alone establishes traceability.
- Preserve cross-observation, cross-output, reference and temporal covariance. Sample a shared uncertainty source once per realization at its declared scope, not once per row. Never silently assume independence, repair a covariance, clip invalid results, discard data or add jitter. Explicit remediation must be recorded with sensitivity analysis.
- Every uncertainty interval has semantics, coverage level, assumptions and method. Distinguish coverage, confidence, posterior credible, prediction and tolerance intervals. Separate pointwise from simultaneous and joint regions. No universal threshold for Gage R&R, TUR, goodness-of-fit or decision risk.
- A design proposal is not an executed experiment. No direct control of apparatus, autonomous experiment actuation or operational certification. Provide import/export contracts and human-approved handoff. Make unsafe/infeasible candidates fail eligibility; never infer equipment limits from the toy examples.
- Verification: analytical/symbolic oracles, external fixtures, simulation with Monte Carlo error, metamorphic tests and failure tests. A single successful seed or agreement between two routines sharing a bug is insufficient. Clearly distinguish source metadata verification, reading the mathematical source and reproducing its results.

## First vertical slice (must be runnable before advanced work)

**Slice 0 (thin, first deliverable).** Deliver this before any other breadth; it touches 02, 03, 05, 07, 09 and 14 only at the depth listed. One quantity kind (temperature or resistance) with units as immutable metadata and explicit conversion functions (no operator overloading, no parser yet); a source graph with one shared reference source and per-reading repeatability; a seeded randomized run order over reference levels with replicates; CSV import of indications with source IDs; OLS, Deming and York straight-line calibration with inverse prediction and its covariance-aware budget through the existing `uq.UncertaintyBudget`; one holdout reference level; a conformity decision from a normal result against a one-sided limit with an inconclusive state; and EVSI of one extra reference measurement versus extra repeats from a conjugate normal model. Export JSON and Markdown. Acceptance: FX-02-SHARED-REF passes in budget, calibration and conformity code; the straight-line fits reproduce FX-05-YORK-PEARSON under both standard-error conventions and FX-05-DEMING; inverse prediction reproduces FX-05-INVERSE including its first-order gap; the conformity decision reproduces FX-14-SPECIFIC-RISK; the EVSI comparison reproduces the ranking of FX-14-CAL-VS-REPEATS; a confounded run order and a failed requirement are shown. Record Slice 0 as its own row in the progress ledger.

**Slice 1 (complete first campaign).** One low-risk synthetic resistance/temperature or displacement calibration campaign: declare SI units and a shared reference error; plan randomized replicated calibration runs; register protocol; import CSV with original indications; fit calibration with uncertain references; predict a new physical quantity with a covariance-aware uncertainty budget; demonstrate a holdout check; apply a user-specified conformity rule; recommend an additional reference measurement or calibration run with a transparent cost model; export reproducible JSON and Markdown. Include one deliberately confounded design, one expired calibration, one saturation record and one failed requirement. Then extend to thermal vacuum, IMU and structural experiments.

The roadmap is a specification, not a claim of accreditation, source-code completion, or scientific novelty. Work through it autonomously within the repository, but stop before destructive actions, uncontrolled costs or real apparatus operation.
