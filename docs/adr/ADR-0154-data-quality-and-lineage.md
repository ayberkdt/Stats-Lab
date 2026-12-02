# ADR-0154: Data quality, robust summaries and processing lineage

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

The measurement slice imports CSV indications with source identifiers and
content hashes. Work package 09 of the measurement roadmap asks for the
next layer: covariance that survives resampling and clock alignment, quality
checks that flag instead of delete, robust summaries with a defined result
when the usual scale is zero, a refusal of pairwise "covariances" that are
not positive semidefinite, and a processing lineage whose digest changes
with its inputs and configuration.

## Decision

1. **New module `measurement.quality` (layer 5)**, standard library only:
   - `interpolate_with_covariance` (no extrapolation, optional maximum gap)
     [EQ-MEAS-QC-001];
   - `fit_clock` and `ClockAlignment.align` [EQ-MEAS-QC-002];
   - `robust_scale` (scaled MAD, Qn, Sn, degenerate flag) and
     `quality_flags` under a versioned `QualityPolicy` [EQ-MEAS-QC-003];
   - `huber_location` with its asymptotic standard error and weights
     [EQ-MEAS-QC-004];
   - `pairwise_correlation` and `check_covariance` [EQ-MEAS-QC-005];
   - `ProcessingStep`, `Lineage` (immutable, acyclic by construction,
     canonical JSON with a schema version, SHA-256 digest) and
     `content_digest` [EQ-MEAS-QC-006].
2. **Flags are evidence.** No function in the module removes or changes a
   value; a flag carries its severity, evidence and policy version.
3. **No executable deserialization.** A lineage stores transformation
   identifiers, never code; `Lineage.from_json` refuses unknown schema
   versions.

## Consequences

- The versioned dataset types of the roadmap (`MeasurementDataset`,
  `ChannelSpec`, ...), covariance sidecars, timestamp and time-scale
  handling, resource limits for untrusted files, optional HDF5, NetCDF and
  Parquet adapters, multiple-imputation combination, CUSUM and EWMA on
  telemetry, false-alarm rates under dependence and run-level holdout
  leakage checks remain open in work package 09.
- Qn and Sn use the asymptotic consistency constants; their small-sample
  bias (of order `1 / n`) is not corrected.

## Verification evidence

`tests/test_measurement_quality.py`, with fixture IDs in the test names:

- FX-09-INTERP-COV: 0.158125, the shared part 0.04 and 0.095625 without
  correlation and shared term, a simulation within four standard errors,
  refusal of extrapolation and of wide gaps.
- FX-09-CLOCK-ALIGN: standard uncertainties 0.001048 and 4.942e-07,
  correlation -0.8485, and a coverage simulation of 4000 replications.
- FX-09-TN1900-E22: mean 4.2804, standard error 1.081, Huber 3.2067 with
  `u = 0.142`, the estimating equation and the standard-error formula, and
  the deletion alternative 3.2078 and 0.143.
- FX-09-PAIRWISE-NONPSD: correlations 1, 1 and -1, eigenvalues -1, 2, 2,
  refused.
- Qn and Sn against their order-statistic definitions, the degenerate
  identical-majority case, normal consistency by simulation; quality flags
  that keep every record; lineage digests, round trip, cycles, unknown
  parents and schema versions.

References: [REF-POSSOLO-2015], [REF-HUBER-1964], [REF-ROUSSEEUW-CROUX-1993],
[REF-W3C-PROV-2013].
