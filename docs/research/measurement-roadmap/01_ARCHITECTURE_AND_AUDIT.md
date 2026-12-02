# 01 — Repository audit, architecture and interoperability [P0]

## Why and current baseline

The reference checkout has a strong probabilistic-model and inverse infrastructure but no dedicated physical measurement campaign abstraction. `uq/experiment.py` records computational experiments and refinement studies; it is not a physical experiment manager. `uq/budget.py` implements scalar correlated GUM propagation, expanded uncertainty, adaptive Monte Carlo and comparison with the law of propagation. `design/classical.py` implements approximate/exact optimal design for linear or locally linear regression; `design/bayesian.py` uses known-scale Gaussian observations, and `design/nonlinear_optimal.py` uses independent Gaussian noise and Gaussian prior. `inference/power.py` implements mean-test planning. `inverse/observation_laws*.py` has normalized likelihoods, including censoring, heteroscedasticity and state-dependent covariance; `validation/calibration.py` concerns probabilistic forecast calibration, not instrument calibration. Verify these observations at HEAD before acting.

## A. Audit deliverables

Build a feature matrix with current import path, signature, dependencies, limitations, reference and test. Search symbols for calibration, units, uncertainty, covariance, time series, PSD, traceability, Gage, power, conformity, EVSI, sensor and observation. Identify algorithms to reuse, extend or genuinely add. Inspect `modeling/model.py` evaluation counters, named child streams, batch hooks; `linalg` operators/covariance factors; `inverse` protocols, profile likelihood and posterior; `risk` VOI; `methodlab` reproducible study design; `filtering` state-space and consistency; `workflow` records/report; `aerospace` thermal correlation, attitude and power. Document exact names rather than assuming them. Identify optional accelerators and licensing constraints. Run baseline tests or a feasible subset and preserve output; distinguish pre-existing failures from regressions.

## B0. Layer map at the reference commit and the placement it forces

Read from `tests/test_architecture.py` at `d651331`: `foundations`, `numerics`, `linalg` = 0; `optimization`, `sampling`, `probability`, `statistics`, `distributions` = 1; `inference`, `multivariate`, `uq`, `processes`, `information` = 2; `monte_carlo`, `modeling`, `causal`, `generative` = 3; `propagation`, `inverse` = 4; `design`, `reliability`, `sensitivity`, `validation`, `surrogates` = 5; `risk`, `systems`, `cost`, `filtering`, `data_assimilation`, `conformal` = 6; `workflow`, `timeseries`, `methodlab`, `aerospace` = 7; `visualization` = 9. The test rejects an import of a higher layer and any cycle; same-layer imports are allowed. Re-read the map at HEAD before acting.

Consequences that the table in B must respect:

- `timeseries` and `aerospace` sit at layer 7. A measurement package below 7 cannot reuse the existing overlapping Allan deviation (`aerospace/attitude_estimation.py`), the CUSUM and GLR monitors (`aerospace/health_monitoring.py`) or `timeseries` code. Move the numerical kernels down into a new low-layer module (proposed `probstat.signal`, layer 1, depending only on `numerics` and `linalg`) and keep the aerospace names as thin re-exports with bit-identical results, guarded by migration tests. Do not move `timeseries` itself in this roadmap.
- The observation chain is consumed by `inverse` (4) and `design` (5). Its structural protocols (`ObservationModel`, `ObservationBatch`, `CovarianceLike`, `MeasurementSource`, `ResultEvidence`) therefore live at layer 2 or lower; `uq` (2) already holds `QuantityOfInterest` and the budget, so it is the natural home. Concrete instrument chains can live higher.
- Calibration uses `inverse` (4) and `inference` (2); MSA uses `inference.mixed_models` (2). A `probstat.measurement` package at layer 5 can import both, sits beside `design` and `validation`, and can be imported by `risk` (6) and `workflow` (7). `design` must not import `measurement` concrete classes unless the acyclicity test still passes; prefer the layer-2 protocol.
- Units, dimensions, scale types and source identifiers are records without numerical dependencies: `foundations` (0).
- Conformity and VOI go to `risk` (6), which already has `DecisionProblem` with `expected_value_of_perfect_information` and `preposterior` (`risk/decision.py`); campaign orchestration goes to `workflow` (7).

Add every new package to `LAYER` in the same commit that creates it.

Placement of the work packages that v3 added, under the same rule:

- Scale types and the meaningfulness registry (02 C) are records: `foundations` (0). The diagnostic that inspects a computed statistic lives with the statistic's caller, not in `foundations`.
- Detection capability (05 E) needs calibration results and censored likelihoods: `measurement` (5), importing `inverse` (4) for `CensoredGaussianLaw`.
- Agreement and reliability coefficients (06 F) depend on ANOVA and factor analysis in `inference` (2): place the pure estimators in `inference` or `statistics` so that `validation` and `measurement` can both import them; place study orchestration in `measurement`.
- Proficiency-testing scores and consensus estimators (06 E) are random-effects meta-analysis: pure estimators in `inference` (2), reusing `mixed_models`; reporting in `measurement`.
- Generalizability D-studies (06 G) are design problems: estimators in `inference`, search in `design` (5).
- Lenth PSE and alias algebra (07) belong with the DOE code in `design` (5); the GF(2) word algebra is a pure function suitable for `numerics` (0) if reused elsewhere.
- Data alignment and pairwise-deletion checks (09) are numerical kernels: `signal` (1) for interpolation operators, `linalg` (0) for PSD checks.

## B. Proposed dependency layout (adapt to actual architecture map)

| Concept | Proposed placement | Dependency constraint |
|---|---|---|
| Dimension/units and immutable quantity metadata | `foundations` | no high-level imports |
| Covariance algebra, linear operators | existing `linalg` | no measurement dependencies |
| Signal kernels (FFT, filter, time indexing) | `signal` or existing numerical layer | low-level pure numerical operations only |
| Observation records and source identity | `measurement` core or lower-level records module | can depend on foundations, covariance contracts; no inference/design/workflow cycles |
| Instrument and uncertainty composition | `measurement` | lower-level kernels and declared observation adapters |
| Calibration and MSA numerical fitting | existing `inference`/`inverse` + measurement adapters | use dependency inversion; no upward import to orchestration |
| Classical experiment design | `design` or `experiments` | reuse inference and numerical solvers; separate plan metadata if needed |
| Conformity and VOI | `risk` | consume measurement result via protocol or lower-level record |
| Campaign orchestration | `workflow` | highest layer before visualization |
| Examples specific to application | `aerospace` or `examples` | no import from lower layers back to applications |

Do not force this tree if architecture tests require different names. A lower-level `ObservationModel` structural protocol can avoid a circular import between design and measurement. Keep rich domain records separate from numerical arrays; provide adapters to existing `ProbabilisticModel`, `ObservationLaw`, `DifferentiableForward`, `NoiseModel`, `JointInput`, `QuantityOfInterest`, `EvaluationRequest` where applicable. Check actual exported signatures.

## C. Shared contracts

- `ObservationModel`: `simulate(theta, design, context, rng) -> ObservationBatch`; `log_likelihood(observations, theta, design, context) -> float`; optional `mean`, `covariance`, `jvp`, `vjp`, `score`, `fisher`, with explicit capabilities and declared domain. Normalized likelihood required for evidence and EIG; a pseudo-likelihood cannot be passed as exact.
- `ObservationBatch`: stable observation IDs, dimensions, units, ordered index, missing/censored masks, source IDs, covariance representation, provenance. Reordering or restriction must subset all aligned fields and covariance; never treat missing as zero.
- `DesignCandidate`: controlled factors, instrument/calibration choices, timing, independent experimental units, resource requirements, constraints, cost; separate proposed from executed settings.
- `ResultEvidence`: method and semantic kind; assumptions, valid scope, convergence/status, diagnostics, model evaluations/cost, numerical error, data IDs/hash, seed lineage, algorithm version, source references and warnings.
- `MeasurementSource`: unique source ID, probability model or bounded uncertainty, evaluation method A/B, scope (point/channel/run/session/reference/campaign), effect function, unit and provenance. Duplicate source IDs are one latent variable, not independent copies. Correlations among distinct sources are explicit.
- `CovarianceLike`: dimension, apply, diagonal, optionally solve/logdet/sample/subset; capability checks, SPD versus PSD distinction, explicit numerical tolerances. Do not require inversion of singular shared-error models.

## D. Integration requirements

Preserve deterministic seed lineage by stage, run, replicate and source; do not use Python's salted `hash()` for persistent seeds. Parallel tasks must return stable ordering. Evaluation counter counts actual attempted/completed simulator calls; calibration overhead and low/high fidelity costs distinguished. Store both physical-run count and simulator-run count. Use canonical serialization for dataclasses, enums, tuples, missing states, units, covariance representation and provenance; unsupported callables need registered IDs + version/hash, never pickle arbitrary executable payloads. Round only at display boundaries.

Introduce ADR for the new topology and compatibility choices. Add architecture tests for import cycles, package layer map and shared contracts. Maintain zero mandatory dependencies; optional numerical extras must be documented and tested on both paths where feasible. No top-level I/O or large fixture loads at import time.

## E. Acceptance

- Existing suite passes or remaining failures are documented with baseline evidence; no upward import or cycle. A numerical observation from the same declared model produces equivalent likelihood in existing inverse and new design adapters on a linear-Gaussian fixture.
- Source identity survives serialization and reordering, covariance subsetting agrees with explicit dense calculation; seed reproducibility holds with serial/parallel execution.
- All work packages have traceable IDs and evidence states; public names and docs regenerated only by the actual repository tooling. The first vertical slice runs without optional dependencies except plotting if requested.
- The roadmap gate (17) passes on the roadmap package that was used, and its `data/check_report.txt` is attached to the progress ledger.
