# Measurement expansion: progress ledger

One row per work package of the [measurement roadmap](measurement-roadmap/00_START_HERE.md),
plus the first vertical slice. A row moves to *done* only when its
acceptance tests run green with fixture IDs in their names and its decision
record is merged. Decision records ADR-0146 to ADR-0165 are reserved for
work packages 01 to 18 in table order, with the last two as spares.

Roadmap gate on the in-repository copy:
`python docs/research/measurement-roadmap/tools/check_roadmap.py docs/research/measurement-roadmap`
reports `files=26 refs=195 cited_refs=195 fixtures=128 cited_fixtures=128
errors=0 warnings=0` (2026-12-02); the full report is
[`data/check_report.txt`](measurement-roadmap/data/check_report.txt).

| Package | Priority | Decision record | Status | Evidence |
|---|---|---|---|---|
| Slice 0 (vertical) | P0 | ADR-0146 | done | `tests/test_measurement_slice0.py`: FX-02-SHARED-REF, FX-02-UNIT-COV, FX-02-ORDINAL-FLIP, FX-05-YORK-PEARSON, FX-05-DEMING, FX-05-INVERSE, FX-14-SPECIFIC-RISK, FX-14-EVPI-EVSI, FX-14-CAL-VS-REPEATS, confounded run order, failed held-out level |
| 01 Audit, architecture, contracts | P0 | ADR-0146 | partial | topology settled and `measurement` added to the layer map; observation-model protocols, `CovarianceLike` and the feature matrix not started |
| 02 Measurands, units, scales, records, sources | P0 | ADR-0147 | partial | units, scales, source graph and CSV records in the slice; `tests/test_measurement_measurand.py`: FX-02-GUM-H6, FX-02-TN1900-E1 (unit-expression parser, decibel levels, timestamps with scale and epoch, measurand records, method-defined quantities and variance shares in `foundations.units`, `foundations.timescales`, `measurement.measurand`); reference frames and conversions between time scales not started |
| 03 GUM, vector, implicit, functional | P0 | ADR-0148 | partial | display rounding with nearest and round-up modes (`workflow.round_to_uncertainty`): FX-03-ROUND, FX-03-GUM-ROUNDING; `tests/test_uq_gum.py`: FX-03-TYPEB, FX-03-TYPEA-T, FX-03-WS, FX-03-JOINT, FX-03-KRAGTEN, FX-03-GUM-H2, FX-03-SQUARE, FX-03-GUM5-EX16, FX-03-JCGM101-MASS, FX-03-GUM5-EX7, FX-03-IMPLICIT, FX-05-GUM5-EX13 (Type A/B, Welch-Satterthwaite, vector, second-order and implicit propagation in `uq.gum`); functional measurands, multivariate t, Monte Carlo validation of vector results and non-Gaussian coverage regions not started |
| 04 Instruments and observation chains | P0 | ADR-0149 | partial | `tests/test_measurement_instruments.py`: FX-04-ADC, FX-04-QUANT-AVERAGING, FX-02-SHARED-REF (quantizer with exact code probabilities and information, resolution assessment, static responses, backlash, rotation, first-order sensor, exposure operator with adjoint, Gaussian-quantized chain in `measurement.instruments`); colored noise, drift, timing jitter, dither, `InstrumentSpec`, a general operator chain and the `InverseStudy` adapter not started |
| 05 Calibration, errors-in-variables, detection | P0 | ADR-0150 | partial | OLS, Deming, York and inverse prediction in the slice; `tests/test_measurement_calibration_detection.py`: FX-05-GUM-H3, FX-05-STRD-NORRIS, FX-05-STRD-PONTIUS, FX-05-LOD-NORMAL, FX-05-LOD-POISSON, FX-05-FIELLER (weighted polynomial calibration with extrapolation flag, detection limits, Fieller sets); nonlinear and multichannel calibration, Bayesian errors-in-variables, calibration intervals not started |
| 06 MSA, agreement, proficiency, reliability | P0 (A-D), P1 (E-G) | ADR-0151 | partial | `tests/test_measurement_msa_agreement.py`: FX-06-GRR-BALANCED (with projection-matrix check), FX-06-GUM-H5, FX-06-GUM5-EX12, FX-06-TN1900-E28, FX-06-NIST-NESTED, FX-06-CCC-BIAS, FX-06-TN1900-E31 (balanced ANOVA components, gauge ratios, nested levels, Bland-Altman with trend, concordance); REML for unbalanced designs, variance-component intervals, control charts and sections E-G not started |
| 07 Classical DOE and randomization | P0 | ADR-0152 | partial | `tests/test_doe_factorial.py`: FX-07-FRAC-2-4-1, FX-07-NIST-EDDY, FX-07-PB12, FX-07-DSD-6, FX-07-CCD-BBD, FX-07-LENTH, treatment confounded with day, planted `AB` read as `C`; full and fractional factorials with alias algebra, screening and response-surface designs, Lenth's method in `design.factorial`; split-plot with REML, mixtures, minimum aberration, augmentation and permutation analysis not started |
| 08 Power, precision, assurance, stopping | P0 | ADR-0153 | partial | `tests/test_design_planning.py`: FX-08-ANOVA-POWER, FX-08-SHARED-FLOOR, FX-08-DESIGN-EFFECT, FX-08-TOST-POWER, FX-08-GROUP-SEQ (with a simulation check), FX-08-NIST-SAMPLESIZE, assurance against quadrature (`design.planning`); alpha spending, simulation-based power for mixed models, cost curves and the planning report not started |
| 09 Data ingestion, QC, provenance | P0 | ADR-0154 | partial | CSV import with source IDs and content hashes in the slice; `tests/test_measurement_quality.py`: FX-09-INTERP-COV, FX-09-CLOCK-ALIGN, FX-09-TN1900-E22, FX-09-PAIRWISE-NONPSD (interpolation covariance, clock alignment, robust scales, Huber location, semidefinite check, quality flags, processing lineage in `measurement.quality`); versioned dataset types, covariance sidecars, time scales, resource limits, optional format adapters, multiple imputation and telemetry monitors not started |
| 10 Dynamic metrology and signal | P1 | ADR-0155 | not started | |
| 11 Fusion, inference, identifiability | P1 | ADR-0156 | not started | |
| 12 Measurement-aware optimal design | P1 | ADR-0157 | not started | |
| 13 Scientific interpretation and validation | P1 | ADR-0158 | not started | |
| 14 Conformity, decision risk, value of information | P1 | ADR-0159 | partial | normal conformance probability, decision with an inconclusive state, normal EVPI and EVSI, calibration against repeats in the slice; global consumer's and producer's risks with guard bands (FX-14-GLOBAL-RISK, FX-14-JCGM106); value of information beyond the normal case not started |
| 15 Traceability and recalibration | P1 | ADR-0160 | not started | |
| 16 Workflow and aerospace laboratories | P1 | ADR-0161 | partial | `workflow.calibration_report` (JSON and Markdown) in the slice; laboratories not started |
| 17 Testing, benchmarks, documentation, release | All | ADR-0162 | partial | guide `docs/foundations/measurement-and-calibration.md`, learning-path step S21, regenerated API and mathematical references |
| 18 Research extensions | P2 | ADR-0163 | not started | |
