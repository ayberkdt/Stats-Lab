# ADR-0170: Observation records, provenance, parallel seeds and run-level leakage

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work packages 01 (architecture and contracts) and 09 (data acquisition
quality and provenance) of the measurement roadmap name shared records that
inverse problems, designs and result reports must agree on: an observation
batch, a design candidate and a result evidence record, each with canonical
serialization. They also ask for deterministic seed lineage for parallel
tasks, a provenance graph with content digests, resource limits when reading
untrusted files, vector-valued multiple-imputation pooling, a run-level
leakage check, and the false-alarm rate of the monitors under dependent data.
Until now the CUSUM and EWMA average run lengths assumed independent
observations, `read_indications_csv` read any file in full, and the lineage
of `measurement.data.quality` covered processing steps but not runs, results or
parent digests.

## Decision

1. **`core.evidence_records` (layer 0)**: immutable `ObservationBatch`
   (identifiers, values with `None` for missing, units, source identifiers,
   censoring mask, dense covariance, provenance identifiers),
   `DesignCandidate` (proposed factors apart from executed settings,
   instruments, calibrations, timing, independent units, resources,
   constraints, cost) and `ResultEvidence` (method, semantic kind,
   assumptions, scope, status, diagnostics, evaluation count, cost,
   numerical error, data identifiers and hash, seed lineage, algorithm
   version, references, warnings). Each has canonical JSON (sorted keys, no
   whitespace, no `NaN`, record kind and schema version), a SHA-256 digest
   and `from_json`, which refuses an unknown kind or schema version
   [EQ-MEAS-OBS-005]. `ObservationBatch.restrict` subsets every aligned field
   and takes `Sigma[I, I]` [EQ-MEAS-OBS-004]. The records sit in
   `core` because they have no numerical dependency; `inverse` (4) and
   `measurement.design` (5) can import them without a cycle.
2. **`core.seed_lineage` (layer 0)**: `SeedLineage` derives the seed of
   a named task as `derive_seed(root, stage, name)` (SplitMix64, no use of the
   salted `hash`), refuses repeated names in one claim and records
   `(stage/name, seed)` pairs; `run_named_tasks` runs tasks serially or in a
   thread pool and returns results in the order of the names
   [EQ-MEAS-OBS-006]. It builds on `derive_seed` instead of adding a second
   mixing rule.
3. **`measurement.data.provenance` (layer 5)**: `ExperimentRun` (planned and actual
   conditions kept apart, record identifiers, data digest, seed),
   `ProvenanceNode` (`data`, `transformation` or `result`) and
   `ProvenanceGraph`, acyclic by construction. The digest of a node hashes
   its content together with the digests of its parents, so a change of an
   input or a configuration changes every descendant and no other node;
   `from_json` refuses cycles, unknown parents, a stored digest that does not
   match, and unknown schema versions [EQ-MEAS-QC-015]. It complements
   `quality.Lineage`, which keeps its own format and digest.
4. **`measurement.data.run_leakage`**: `check_run_leakage` reports runs and
   records present in both a calibration and a validation set, and records
   without a run identifier [EQ-MEAS-QC-016].
5. **`measurement.inference.imputation_vector.rubin_pool_vector`**: Rubin's rules for a
   vector estimand with `W`, `B`, `T`, componentwise missing information and
   the average relative increase in variance [EQ-MEAS-QC-017]. The
   multivariate reference distribution and degrees of freedom of Li,
   Raghunathan and Rubin are not implemented: the roadmap does not give them.
6. **`measurement.data.records.read_indications_csv`** takes an optional
   `limits: ResourceLimits | None`; the default is `ResourceLimits()`. The
   size of a file is measured before it is read, and bytes, rows (header
   included), columns and field length raise `ResourceLimitError` at the
   first violation [EQ-MEAS-QC-008]. This changes the default behaviour for
   files above 16 MB or 200 000 rows; pass larger limits explicitly for those.
7. **`measurement.quality_control.monitor_dependence.false_alarm_study`**: seeded simulation
   of in-control stationary AR(1) data through a `CusumMonitor` or
   `EwmaMonitor` with the signal probability and restricted mean run length,
   each with its Monte Carlo standard error, and the ratio to an independent
   Brook-Evans value [EQ-MEAS-QC-018].

## Consequences

- Equal records have equal digests whatever the insertion order of their
  mappings; a digest says nothing about whether the content is correct.
- Not started: a likelihood adapter that gives the same value in `inverse` and
  `measurement.design` on a linear-Gaussian fixture, a versioned canonical record for a
  single `MeasurementSource` (`uq.SourceGraph` already has a canonical
  description and digest of its own), a registry for transformation identifiers, serial-versus-process
  seed checks beyond threads, optional HDF5, NetCDF and Parquet adapters,
  detection delay under dependence, and false-alarm calibration for other
  dependence structures.
- The simulated ARL under AR(1) is a property of that model; it is evidence
  that the independent value is not safe under autocorrelation, not a
  corrected control limit.
- The average relative increase in variance is the trace form as commonly
  stated; it was not re-checked against the source in this work.

## Verification evidence

`tests/test_measurement_records.py`. No oracle fixture of
`20_ORACLE_FIXTURES.md` covers these records, so each expected value is
recomputed in the test from its definition:

- Batch, candidate and evidence round trips; the digest changes with a
  value, unit, source identifier or covariance entry; restriction to
  `("o3", "o1")` equals the principal submatrix computed in the test; the
  shared-reference case `D = I`, `F = (1, 1)^T`, `W = 4` gives the matrix
  `[[5, 4], [4, 5]]` and the marginal of one observation has variance 5.
- Seeds equal `derive_seed(root, stage, name)`; serial and four-thread runs
  of twelve tasks return identical results in name order.
- A changed raw digest changes exactly `clean`, `fit` and `report`; a changed
  configuration changes the transformation and its result; a cycle, a
  tampered digest and a schema version 9 are refused.
- Vector pooling of `(1, 2)` and `(3, 6)` with identity covariances gives
  `Q_bar = (2, 4)`, `B = [[2, 4], [4, 8]]`, `T = [[4, 6], [6, 13]]`, `gamma =
  (3/4, 12/13)` and `r_bar = 7.5`; contrasts and componentwise missing
  information agree with `rubin_pool` at absolute 1e-11.
- Files above `max_bytes`, `max_rows`, `max_columns` or `max_field_length`
  are refused, a file at the row limit is read.
- With `phi = 0` the CUSUM (`k = 0.5`, `h = 3`, one-sided, 2000 replications,
  seed 7) and the EWMA (`lambda = 0.2`, `L = 2.7`) run lengths lie within four
  Monte Carlo standard errors of the Brook-Evans values 117.59 and 237.42; at
  `phi = 0.5` the CUSUM restricted mean run length is 44.7 (standard error
  1.08, 1500 replications), a ratio of 0.38 to the independent value.

References: [REF-NIST-FIPS-180-4], [REF-STEELE-LEA-FLOOD-2014],
[REF-W3C-PROV-2013], [REF-RUBIN-1987], [REF-BROOK-EVANS-1972],
[REF-JCGM-100-2008].
