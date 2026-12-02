# 09 — Physical data acquisition contracts, quality and provenance [P0; HDF5/NetCDF/Parquet adapters P2]

## Scope

This package provides import, validation, synchronization and processing lineage for real measurements, without controlling hardware.

- Keep the core offline and dependency-free: CSV, JSON and JSONL through the standard library.
- External HDF5, NetCDF and Parquet adapters are optional, run only with their extras installed, and carry schema tests.
- Reuse the existing missing-data, robust inference, time-series change-point and GP anomaly tools.

Motivating sources:

- FIDUCEO (R19) and the metrological uncertainty analysis of historical satellite observations by Mittaz, Merchant and Woolliams (R155) for explicit covariance;
- W3C PROV (R29) for provenance;
- the PTB digital calibration certificate (R20) for machine-readable calibration evidence;
- the FAIR principles (R149) for findable, accessible, interoperable and reusable records.

## A. Schema and ingestion

**Types.** Define versioned `MeasurementDataset`, `ChannelSpec`, `MeasurementRecord`, `ExperimentRun`, `QualityFlag`, `ProcessingStep` and `ProvenanceNode`, aligned with 02.

**Required fields.**

- IDs: campaign, run, unit, channel, record.
- Raw original text or ADC code, and unit.
- Timestamp with time scale and epoch.
- Sensor and calibration IDs, and condition or environment.
- Missing, censoring and saturation flags.
- Uncertainty model and source IDs.
- Raw-file digest and row location.

Separate planned from actual conditions. Support vector observations and a covariance sidecar indexed by stable observation IDs.

**Detect:** duplicated IDs, conflicting metadata, bad encoding, unknown units, nonfinite numbers, timestamp ambiguity, missing required fields and inconsistent lengths.

**Never guess.** Do not auto-guess units, decimal conventions or time zones: the import configuration states them. Preserve the exact bytes, or an immutable source digest, and the raw record fields. Transformations create new datasets.

**Security.** Do not read untrusted huge files without resource limits. No executable deserialization.

## B. Time alignment and resampling

**Ordering and interpolation.**

- Stable timestamp ordering with a declared duplicate policy. Relative and absolute times are explicit.
- Nearest, linear or spline alignment with a tolerance and a maximum gap. No silent extrapolation.
- Covariance propagates through the linear interpolation matrix or a declared nonlinear method (FX-09-INTERP-COV: two samples with standard deviations 0.4 and 0.3, correlation 0.5 and a shared calibration standard uncertainty 0.2, interpolated with weight 0.25, give variance 0.158125). Of that, 0.04 is the shared part, which no resampling can average away. Ignoring correlation and the shared term would give 0.095625.
- Interpolated values are dependent. They are not additional independent measurements.

**Clocks.**

- For two clocks, fit offset and drift from synchronization anchors with their uncertainty. With thirteen anchors over an hour and 2 ms timing noise, the offset and drift estimates correlate at -0.8485, and the 95 % drift interval covers the true drift in 4000 repeated experiments at 0.9463, within about one Monte Carlo standard error (0.0034) of the nominal rate (FX-09-CLOCK-ALIGN: -0.8485, 0.9463, 0.0034). Aligned timestamps inherit this covariance.
- Model timing jitter to first order through the signal derivative, or sample it jointly.
- Detect discontinuities and leap-second limitations. Preserve the uncertainty of aligned timestamps.

**Windows and downsampling.** For integration over an exposure window, record the duration. Downsampling requires appropriate anti-alias treatment (10).

## C. Quality-control pipeline

### C1. Checks and flags

- Schema, range and physical-plausibility checks, and instrument validity.
- An expired calibration, or a value outside the calibrated range, is a flag, not an automatic deletion.
- Distinguish a true physical exceedance from sensor clipping.
- Completeness, dropout runs, stuck-at codes, clipping, duplicated packets, spikes, discontinuities and drift.
- User-defined policies with versioned thresholds. Each flag carries a severity and its evidence.

### C2. Robust scale

The median absolute deviation is zero whenever more than half of the values are identical, so it cannot be the only robust scale. Offer the Qn and Sn estimators of Rousseeuw and Croux (R154) and define the behaviour when every estimator returns zero. Use time-aware algorithms for nonstationary signals.

### C3. Missingness

- MCAR, MAR and MNAR (in the framework of Rubin, R150) are assumptions about the missingness mechanism. They cannot be determined from the data alone.
- Retain the masks and the reasons.
- Use existing imputation or likelihood marginalization only under explicit assumptions. Combine multiple-imputation uncertainty correctly (R151), and provide a sensitivity analysis for MNAR.
- Censoring is neither missingness nor an exact threshold measurement (R70; see 05 E).
- Pairwise deletion can yield a "covariance" that is not positive semidefinite. The fixture FX-09-PAIRWISE-NONPSD (three variables, nine rows, pairwise correlations 1, 1 and -1, minimum eigenvalue -1.0) shows a case where every pairwise correlation is individually valid. Detect this and refuse to use the matrix as a covariance without explicit, recorded remediation.

### C4. Outliers and anomalies

- Keep the raw record, annotate it, and compare the analyses with and without it under a declared rule. Never remove a physical anomaly automatically.
- **Published case** (NIST TN 1900 E22, R160, read). Twenty-four copper determinations in flour include one value of 28.95 µg/g among values near 3.
  - The mean is 4.28 µg/g with standard error 1.08. A Huber M-estimate (k = 1.5, MAD scale) gives 3.21 µg/g with u = 0.14 µg/g (FX-09-TN1900-E22: 4.2804, 1.081, 3.2067, 0.142).
  - Deleting the value gives the same numbers here, but the robust estimate keeps the record and needs no deletion decision.
  - The report gives the estimator, its tuning constant and the scale estimator, because the default k = 1.5 is a choice.
- For telemetry, detect shifts and drift against a held-out nominal baseline. Use Page's CUSUM (R152) and EWMA (R153) through the existing monitors after they move to `probstat.signal` (01 B0), and the GP anomaly tools.
- Report false-alarm rate and detection delay under temporal dependence.
- Avoid data leakage. Calibration and training, threshold tuning, and validation are separated by independent run or session, not by random points from the same trajectory.

### C5. Processing lineage

- `ProcessingStep` records input hashes, configuration, code version, seed, output hashes, time, diagnostics and parent IDs.
- The lineage is a DAG with cycle detection, serialized as deterministic canonical JSON with a schema version.
- Reconstruction is reproducible through registered transformation IDs, with no arbitrary code execution.
- Raw data is never overwritten.
- The export report includes exclusion reasons, sample and independent-unit counts, covariance assumptions and the audit trail. PROV (R29) gives the vocabulary (entity, activity, agent). A full semantic-web implementation is not required.

## D. Tests and deliverables

- **CSV round trip:** quoted fields, Unicode IDs, missing, censored and saturated values, units, and UTC and relative timestamps.
- **Malformed input:** a malformed fixture, plus security and resource-limit tests.
- **Covariance operations:**
  - Restriction and reordering exactly match a dense oracle.
  - Linear interpolation `A Sigma A^T` is compared with direct simulation (FX-09-INTERP-COV).
  - Shared calibration covariance is unaffected by resampling.
  - Pairwise-deletion non-PSD is detected (FX-09-PAIRWISE-NONPSD).
- **Alignment:** a known clock offset and drift with their uncertainty; a missing block is flagged.
- **QC behaviour:**
  - A spike is retained.
  - Identical values give MAD = 0 with defined behaviour, and Qn/Sn are tested.
  - False-positive rate on a correlated baseline.
  - Run-level holdout leakage checks.
- **Provenance:** the digest changes when the input or the configuration changes; canonical order is stable; there is no cycle; an unknown schema migration fails explicitly.
- **Templates:** an example run sheet and an actual-data import template, never fabricated real data.
- **Documentation:** privacy and data-retention responsibility, and hardware limits.

**Sources:** R19, R20, R29, R70, R149, R150, R151, R152, R153, R154, R155, R160.
