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

1. **New module `measurement.data.quality` (layer 5)**, standard library only:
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

## Amendment: datasets, covariance sidecars, resource limits, imputation and monitors

Work package 09 continues with these additions, all standard library only
and in `uncertis.measurement` (layer 5):

1. **`measurement.data.datasets`**: `ChannelSpec` (unit, scale type, time scale,
   epoch, source IDs), `MeasurementDataset` (unique record IDs, one finite
   column per channel with `None` for a missing value, optional timestamps
   as `core.timescales.TimeStamp` values) with canonical JSON,
   `DATASET_SCHEMA_VERSION = 1`, a SHA-256 digest, and refusal of unknown
   schema versions [EQ-MEAS-QC-007]; `CovarianceSidecar`, dense or
   `F F^T + diag(d)`, keyed to channel IDs, checked for symmetry and
   positive semidefiniteness with `check_covariance`, with exact
   restriction and reordering [EQ-MEAS-QC-009].
2. **`measurement.data.limits`**: `ResourceLimits` (bytes, rows, columns, field
   length, nesting depth) and readers for CSV, JSON and JSON Lines that raise
   `ResourceLimitError` at the first violation, test the depth before the
   parser runs and refuse `NaN`, `Infinity` and repeated keys
   [EQ-MEAS-QC-008].
3. **`measurement.inference.imputation.rubin_pool`**: Rubin's rules with the
   Barnard-Rubin degrees of freedom [EQ-MEAS-QC-010].
4. **`measurement.quality_control.monitors`**: `CusumMonitor` and `EwmaMonitor` on
   standardized observations and the average run length by the Brook-Evans
   Markov chain, one-sided and two-sided for the CUSUM [EQ-MEAS-QC-011],
   [EQ-MEAS-QC-012].

### Consequences

- The `ResourceLimits` readers are new entry points; `read_indications_csv`
  does not use them yet.
- The Markov-chain ARL is an approximation that converges with the number of
  cells; the two-sided CUSUM chain has `N^2` states and a dense solve, so
  its cost grows as `N^6`. All ARL values assume independent standardized
  observations; false-alarm rates under temporal dependence, run-level
  holdout checks for telemetry and a sensitivity analysis for MNAR remain
  open.
- No time-scale conversion is added; the dataset refuses to subtract
  timestamps of different scales or epochs.
- HDF5, NetCDF and Parquet adapters are not started: the repository has
  optional extras only for plotting and NumPy, and a format library would be
  a new dependency.
- Version-1 JSON is the only schema; no migration exists.

### Verification evidence

`tests/test_measurement_datasets_monitors.py` (no new fixtures; analytic
recomputation and seeded simulation within four Monte Carlo standard errors):

- Dataset JSON round trip, digest sensitivity, refusal of schema version 2,
  repeated record IDs, ragged columns, unknown units, `NaN` and mixed clocks;
  sidecar low-rank assembly against `F F^T + diag(d)` and restriction against
  the dense oracle at relative 1e-12.
- Resource limits: a 5 MB stream with `max_bytes = 1000` serves 1001 bytes; a
  100000-deep array is refused before parsing.
- Rubin's rules recomputed for `m = 5`, the Barnard-Rubin value, the limit
  `nu_com -> infinity` and `B = 0`; a seeded proper-imputation study with the
  mean of `T` against the variance of the pooled mean.
- ARL: EWMA with `lambda = 1` equals `1 / P(|z| >= 3)` at relative 1e-12 for
  1, 11 and 101 cells; a one-cell CUSUM equals `1 / P(z >= h + k)`; one-sided
  CUSUM (`k = 0.5`, `h = 4`) goes 335.014, 335.280, 335.346, 335.362 for 50,
  100, 200 and 400 cells; two-sided (`k = 0.5`, `h = 3`) with 8 and 16 cells
  and Richardson extrapolation 58.81 against a simulation of 58.88 (standard
  error 0.70); one-sided in-control 117.59 against 118.63 (1.47), shifted by 1
  6.404 against 6.391 (0.043); EWMA (`lambda = 0.2`, `L = 2.8`) 312.95
  against 308.02 (5.56), shifted by 1 9.397 against 9.307 (0.078).

References: [REF-RUBIN-1987], [REF-BARNARD-RUBIN-1999], [REF-PAGE-1954],
[REF-ROBERTS-1959], [REF-BROOK-EVANS-1972], [REF-W3C-PROV-2013].
