# ADR-0146: Measurement package topology and the first calibration slice

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

The library had a strong probabilistic-model, budget and inverse
infrastructure but no physical measurement abstraction: `uq.budget` gives
scalar correlated GUM propagation, `uq.experiment` records computational
experiments, `validation.calibration` concerns forecast calibration, and
`design` plans regression experiments. A calibration campaign (units, shared
reference standards, a randomized run plan, recorded indications, a fitted
line, an inverse prediction, a conformity decision and the value of the next
measurement) could not be expressed end to end.

The layer map of `tests/test_architecture.py` is binding: a module imports
only its own layer or a lower one, and the import graph stays acyclic.
Constraints carried over: no runtime dependency, every formula traced to an
`EQ-` record and a source, existing names and seeded results unchanged, new
names experimental.

## Decision

1. **Placement follows the layer map.**
   - Units, dimensions and scale types are records without numerical
     dependencies: `foundations.units` and `foundations.scales` (layer 0).
   - Measurement sources and their scoped covariance live beside the
     uncertainty budget: `uq.measurement_sources` (layer 2), so `inverse` (4)
     and `design` (5) can consume them. The name is `MeasurementSource`
     because `uq.UncertaintySource` already names the simulation taxonomy.
   - A new package `probstat.measurement` at layer 5 holds calibration lines,
     inverse prediction, indication records and held-out checks. It may
     import `inverse`, `inference`, `uq` and the foundations and is imported
     by `risk` (6) and `workflow` (7).
   - The seeded run plan is classical design: `design.run_order` (layer 5).
   - Conformity decisions and the closed-form normal value of information
     go to `risk.conformity` (layer 6). The existing discrete
     `risk.DecisionProblem` is unchanged.
   - The campaign report is orchestration: `workflow.measurement_report`
     (layer 7).

2. **Units are metadata with explicit conversion.** A unit carries a
   dimension with rational exponents, a kind and an affine map to its
   coherent SI unit [EQ-MEAS-UNIT-001]. Conversion between kinds of one
   dimension (absolute temperature and temperature difference, energy and
   torque) is refused; covariances convert with the scales only
   [EQ-MEAS-UNIT-002]. There is no unit-expression parser in this slice; the
   registry is a fixed table.

3. **Sources are scoped latent variables.** A `MeasurementSource` has an
   identifier, a standard uncertainty, an evaluation type, a scope
   (observation, channel, run, session, reference, campaign) and a law. Every
   observation that shares a scope key shares one latent instance, so a
   duplicated source ID is one variable, not independent copies. The
   covariance is `A Sigma_s A^T` [EQ-MEAS-SRC-001]; sampling draws each
   instance once per realization from a named child stream; serialization is
   canonical JSON with a SHA-256 content hash.

4. **Calibration is a ladder with named conventions.** `ols_line` (exact
   references), `deming_line` (known variance ratio, no standard errors) and
   `york_line` (point-wise uncertainties with correlation)
   [EQ-MEAS-CAL-001]-[EQ-MEAS-CAL-003]. The York result carries both
   standard-error conventions in use: the covariance for stated
   uncertainties taken as known and, separately, the covariance scaled by
   `S / (n - 2)`. `inverse_prediction` builds a covariance-aware
   `uq.UncertaintyBudget` and, on request with a seed, measures the gap of
   the first-order result by Monte Carlo [EQ-MEAS-CAL-004].

5. **Decisions need explicit rules.** `decide_conformity` has no default
   thresholds; between the acceptance and rejection thresholds it returns
   `inconclusive` [EQ-MEAS-CONF-001]. `effective_noise_variance` encodes the
   floor that repeats sharing an offset cannot remove and the reduction an
   independent calibration achieves [EQ-MEAS-VOI-002];
   `normal_value_of_information` gives EVPI and EVSI in closed form
   [EQ-MEAS-VOI-001].

6. **Raw records are never rewritten.** `read_indications_csv` keeps the
   indication as recorded, an empty cell as missing (never zero), flagged
   statuses as excluded-with-reason, and source identifiers per record. A
   reference level can be held out and checked by its normalized error
   against a user-chosen limit [EQ-MEAS-HOLD-001].

7. **Reports keep failures.** `calibration_report` writes JSON at full
   precision with content hashes of the records and the source graph, and
   Markdown with estimates rounded to the two significant digits of their
   standard uncertainty. Failed checks (a held-out level outside its limit, a
   non-accept decision, an unrandomized plan, a non-converged fit) are listed
   first.

## Consequences

- One experimental package (`measurement`) is added; the package count,
  public-name count, equation count, API reference, mathematical reference
  and the README layer diagram are regenerated by the repository tools.
- `risk` gains a continuous, normal-theory value-of-information path beside
  the discrete `DecisionProblem`; the two are not merged.
- Out of scope for this decision and left to the later records of the
  measurement series: a unit-expression parser and reference frames, the
  observation-model protocols (`ObservationModel`, `ObservationBatch`,
  `CovarianceLike`), the moved signal kernels, measurement system analysis,
  power and assurance, data acquisition and provenance beyond content hashes.

## Verification evidence

`tests/test_measurement_slice0.py` asserts every number against a fixture of
the measurement roadmap, with the fixture ID in the test name:

- FX-02-SHARED-REF: covariance `[[5, 4], [4, 5]]`, variance of the difference
  2, of the mean 4.5 and, if independence is wrongly assumed, 2.5; the
  sampled covariance within four Monte Carlo standard errors; subset and
  serialization preserve covariance and hash.
- FX-02-UNIT-COV and FX-02-ORDINAL-FLIP: scale-only covariance conversion
  with the correlation unchanged; the mean order of ordinal codes reverses
  under a monotone recoding while the median order does not.
- FX-05-YORK-PEARSON: slope, intercept, both standard-error conventions,
  `S`, the reduced chi-square and the OLS line; the scaled standard errors
  agree with Cantrell's Table 2 to the printed digits [REF-CANTRELL-2008].
- FX-05-DEMING: the slope for `lambda = 1`, its reciprocal under swapped
  axes, and the OLS limit for `lambda -> inf`.
- FX-05-INVERSE: the estimate, gradient and first-order uncertainty
  recomputed by hand, and a positive first-order gap beyond four Monte Carlo
  standard errors.
- FX-14-SPECIFIC-RISK, FX-14-EVPI-EVSI and FX-14-CAL-VS-REPEATS.
- An end-to-end slice on an eight-record CSV with one missing and one
  flagged indication: the held-out level fails its limit and the report says
  so in JSON and Markdown.

References: [REF-JCGM-200-2012], [REF-JCGM-100-2008], [REF-JCGM-106-2012],
[REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004].
