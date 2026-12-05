# ADR-0168: Experiment protocols, MNAR sensitivity and multi-parent traceability

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Three open items of the measurement roadmap share one concern: a result is
only as good as the record of how it was obtained.

- Work package 07 asks for blocking and Latin squares with a recorded
  randomization: the seed, the generated order and a digest, so that an
  assignment can be audited and reproduced and a later amendment is
  versioned. The library already has restricted randomization for split
  plots (`measurement.design.split_plot.layout`) and seeded run orders (`measurement.design.blocking.run_order`), but
  no record type and no block or Latin-square generator.
- Work package 09 asks for a sensitivity analysis for missing-not-at-random
  values. Rubin's rules exist (`measurement.inference.imputation`), but nothing shows
  how a conclusion depends on the unverifiable missingness assumption.
- Work package 15 asks for chains in which a calibration derives from
  several parents with correlated certificates, and for drift estimated
  from an inspection history that is often only known as an interval
  (out of tolerance). `measurement.traceability.traceability` models a tree and a drift
  model with known parameters.

## Decision

1. **New module `measurement.design.blocking.protocols` (layer 5)**, standard library only:
   - `randomized_complete_block`: every block holds every treatment `r`
     times; the order inside a block is a seeded Fisher-Yates shuffle from a
     child stream keyed by the block label [EQ-MEAS-DOE-011];
   - `cyclic_latin_square`, `is_latin_square` and `randomized_latin_square`:
     the cyclic standard square with rows, columns and symbols permuted by
     seeded shuffles, checked to be a Latin square [EQ-MEAS-DOE-012];
   - `analyze_latin_square`: row, column, treatment and error sums of
     squares, the treatment F statistic and its p value
     [EQ-MEAS-DOE-013];
   - `ExperimentProtocol` and `ProtocolFactor` (factors, levels, blocking,
     randomization restriction, response, declared analysis, version and
     amendment reason) with a SHA-256 fingerprint of the canonical JSON, and
     `RandomizationRecord` (method, seed, parameters, order, digest) with
     `verify`, `reproduce_randomization` and `audit_randomization`
     [EQ-MEAS-DOE-014]. Reproduction runs only registered generators; an
     unknown method is refused and nothing stored in a record is executed.
2. **New module `measurement.inference.missing_sensitivity` (layer 5)**:
   - `delta_adjusted_estimate`, `delta_analysis` and `delta_sensitivity`
     shift the imputed values by `delta`, re-estimate the mean in every
     completed data set and pool with `measurement.inference.imputation.rubin_pool`
     [EQ-MEAS-QC-013];
   - `tipping_point` finds the `delta` nearest zero at which a declared
     one- or two-sided conclusion changes (scan and bisection), and reports
     `found = False` when no change occurs within the range
     [EQ-MEAS-QC-014];
   - `normal_imputations` is a reference MAR imputer (normal model, flat
     prior) so the analysis can be run without an external imputation.
3. **New module `measurement.traceability.multi_parent_chains` (layer 5)**:
   - `TraceabilityDag`, `DagNode` and `ParentLink`: a directed acyclic graph
     with link sensitivities; the total sensitivity of a node to each
     ancestor sums over all paths, so a shared ancestor enters once;
     optional explicit correlations between own errors must form a positive
     semidefinite matrix; cycles, missing parents and unit changes are
     refused; the graph exports to `uq.SourceGraph` and converts from the
     tree `TraceabilityGraph` [EQ-MEAS-TRC-004];
   - `fit_linear_drift`, `DriftObservation` and `LinearDriftFit`: maximum
     likelihood for `a + b t + eps` where each entry is an exact deviation
     or an interval (an out-of-tolerance entry is `[L, inf)` or
     `(-inf, -L]`), by damped Newton iteration with an analytic score and a
     numerical Hessian; asymptotic covariance and a predictive
     out-of-tolerance probability that reuses `LinearDriftModel`
     [EQ-MEAS-TRC-005].

## Consequences

- The Latin-square randomization reaches only squares isotopic to the
  cyclic one; it is a valid restricted randomization of that design, not a
  uniform draw from all Latin squares of order `n`. Incomplete blocks,
  Graeco-Latin squares, repeated measures, run sheets and amendments beyond
  a version number and a reason are not implemented.
- A matching digest shows that a stored record was not edited; it does not
  show that the experiment was run in that order.
- The MNAR analysis shifts every imputed value by one `delta`; pattern-
  specific shifts, regression estimands and tipping points for estimands
  other than a mean are not implemented. The imputations are caller-supplied
  and held fixed while `delta` varies.
- A DAG node must share the unit of its parents and sensitivities are
  constant (linear propagation); nonlinear links, a Monte Carlo propagation
  and certificate-level covariances between calibration coefficients are not
  modelled. The DCC XML adapter of roadmap section 15 B is still open.
- The drift fit is for a history taken between adjustments with one normal
  error scale. An entry known only as `|dev| > L` (sign unknown) is a union
  of two intervals and is not supported; a short or sparse history is
  refused instead of returning a boundary solution, and the covariance is
  asymptotic. The fit does not yet feed `recalibration_interval`.

## Verification evidence

`tests/test_design_protocols.py` (21 tests):

- Hand-computed 3 x 3 Latin square (no roadmap fixture exists for it):
  row, column and treatment sums 30, 29, 31 / 31, 29, 30 / 21, 30, 39,
  `SS_R = SS_C = 2/3`, `SS_Trt = 54`, `SS_E = 14/3`, `F = 81/7`,
  `p = 7/88`, all to relative 1e-12; a noiseless additive response leaves
  `SS_E < 1e-20`.
- Randomized squares are Latin for orders 2 to 6 and 8 over 25 seeds and equal
  the stored permutation of the cyclic square; seed determinism; block
  plans are complete, add-a-block leaves earlier blocks unchanged, and the
  six orders of three treatments occur with frequency 1/6 within five Monte
  Carlo standard errors over 3000 blocks.
- The digest equals an independent `hashlib` computation; an edited order
  fails `verify`, a re-hashed edit and a wrong seed fail the audit; an
  unknown method and an unsupported schema version are refused; the
  protocol fingerprint changes with every field.

`tests/test_measurement_missing_sensitivity.py` (13 tests): closed forms
`Q(delta) = Q(0) + delta k / n` and the quadratic completed-data variance
to relative 1e-12, `B` independent of `delta`, delta zero equal to
`rubin_pool`, and with identical imputations the tipping point equal to the
root of the quadratic to relative 1e-9; the margin changes sign across the
tipping point for the three directions; a seeded check of the reference
imputer within four standard errors.

`tests/test_measurement_traceability_ext.py` (17 tests):

- FX-15-SHARED-STANDARD as a DAG: correlation 0.391609, difference
  uncertainty 0.0320156 (0.0409268 if independent), mean 0.0241091
  (0.0204634 if independent), laboratory 0.0180278, each within half a unit
  of the stored digit; the DAG covariance equals the tree graph and its
  exported source graph to relative 1e-12.
- A diamond worked by hand: `Var(X) = 5.25e-4` against `4.75e-4` with the
  parents taken as independent; opposite sensitivities cancel the shared
  ancestor; path sums `2 * 3 - 1.5 = 4.5`; explicit correlation 0.5 gives
  `Var = u1^2 + u2^2 + 2 rho u1 u2`; correlations 1, 1 and -1 (the pattern of
  FX-09-PAIRWISE-NONPSD) are refused, as are cycles and missing parents.
- Drift: with no censoring the fit equals ordinary least squares with
  `sigma^2 = RSS / n` (relative 1e-8) and the slope standard error
  `sigma / sqrt(Sxx)`; intervals of width 1e-7 reproduce the exact fit; a
  censored history matches an independently coded likelihood maximized by
  Nelder-Mead (slope within 2e-5), the numerical score vanishes, dropping
  the censored entries biases the slope down, and over 12 seeded histories
  the generating slope lies within four standard errors.

Documentation: `tests/test_documentation_contract.py`,
`tests/test_architecture.py` and `tests/test_stability.py` pass.

References: [REF-FISHER-1930], [REF-MONTGOMERY-2017],
[REF-NIST-FIPS-180-4], [REF-RUBIN-1987], [REF-LITTLE-RUBIN-2019],
[REF-JCGM-100-2008], [REF-JCGM-200-2012], [REF-KLEIN-MOESCHBERGER-2003],
[REF-ILAC-G24-2022].
