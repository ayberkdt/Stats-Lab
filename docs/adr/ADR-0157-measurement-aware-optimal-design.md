# ADR-0157: Measurement-aware information gain and optimal designs

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

The classical designs of `design.classical` assume independent observations
with one noise variance, and the Bayesian designs of `design.bayesian`
assume known Gaussian noise. Work package 12 of the measurement roadmap asks
for designs scored with the observation chain: a bias shared by all readings
that caps what repetition can deliver, a noise level that depends on the
condition or on the parameter, and calibration readings that inform the bias
but not the physical parameter directly. It also asks for optimality
certificates that can be checked, and a case study of calibration budget
against new observations.

## Decision

1. **New module `design.measurement_design` (layer 5), standard library
   only.** It imports `design.classical`, `design.bayesian`, `linalg` and
   `foundations`, all at or below the layer of `design`, so no upward
   dependency is introduced. `measurement.*` is not imported: the module
   needs no record types from the measurement slice, and the same-layer
   import would couple two experimental slices for no gain. A
   `measurement.design` module would have had to reimport the whole
   `design.classical` API; the existing design package is the natural home.
2. **Shared-offset information gain** `1/2 ln(1 + v / (r / n + s))`, its
   limit `1/2 ln(1 + v / s)`, the fewest readings that reach a fraction of
   the limit, and the offset covariance for the joint log-determinant form
   [EQ-MEAS-DES-001].
3. **Fisher information with parameter-dependent covariance**
   (`gaussian_fisher_information`), returned as mean term, variance term and
   total [EQ-MEAS-DES-002].
4. **`MeasurementAwareDesignProblem`**: candidates, a basis and a noise
   variance function. It hands the scaled basis `f / sqrt(s)` to the existing
   `d_optimal_design` and `equivalence_check`, so the Kiefer-Wolfowitz
   certificate and the algorithms are the tested classical code
   [EQ-MEAS-DES-003]. Unit noise reproduces the classical design exactly.
5. **c-optimal approximate designs** by a damped multiplicative iteration,
   with the equivalence-theorem certificate for a contrast, and the closed
   form for a straight line on `[-1, 1]` [EQ-MEAS-DES-004, EQ-MEAS-DES-005].
   The undamped step oscillates between two designs on the straight-line
   example and is not used. Convergence of the damped iteration is not
   proved; the certificate is checked at the result. A c-optimal design is
   not unique on a fine grid.
6. **Rounding note.** `round_design_with_report` condenses negligible
   weights, applies the existing efficient rounding and reports the
   D-efficiency retained by the rounded design.
7. **Calibration allocation.** `calibration_information_gain` is the exact
   gain about `theta` alone after marginalizing the offset
   [EQ-MEAS-DES-006]; `search_calibration_allocation` enumerates every split
   of a budget, rejects over-budget pairs before scoring and reports ties.
   The gain is not submodular in this setting (calibration alone gives
   zero), so no greedy guarantee is claimed and the search is exhaustive.

Old Gaussian APIs are unchanged.

## Consequences

- Open in work package 12: Fisher information of quantized observations,
  the nuisance Schur complement and the joint-versus-physics-only
  comparison, a nonlinear EIG that uses the observation chain, exchange and
  greedy search with constraints and cost records, Pareto fronts,
  prior-averaged and robust utility, dynamic excitation and sensor
  scheduling, adaptive campaigns, and the adapters from
  `MeasurementAwareDesignProblem` to the Bayesian and linear-optimal
  problem classes.
- The noise variance of the design problem is known and condition
  dependent; it is not estimated, and parameter-dependent variance enters
  the design only through a user-supplied local linearization.
- Rounding an approximate design to few runs can lose efficiency; the
  report states it, but no exchange improvement is applied automatically.

## Verification evidence

`tests/test_measurement_design.py`, with fixture IDs in the test names:

- FX-12-EIG-SCALAR: 0.8047189562 (computed 0.804719), equal to the exact
  linear-Gaussian gain at relative 1e-12, and a simulation of the log density
  ratio within four standard errors.
- FX-12-EIG-SHARED-OFFSET: 0.6496414921, 0.9521187263 and 1.056482117 for
  1, 5 and 20 readings and the limit 1.098612289; the joint log-determinant
  of `r I + s 1 1'` agrees for n = 1, 2, 5, 20; the sequence increases and
  stays below the limit; without an offset the gain exceeds the limit.
- FX-12-FISHER-HETERO: mean term 1.0, variance term 0.5, total 1.5 at
  theta = 2, c = 0.25; simulation of the squared score within four standard
  errors of 1.5; a two-parameter case with diagonal 1/b^2 and 2/b^2; the
  correlated mean term.
- FX-12-DOPT-QUADRATIC: `det M = 4/27` (0.1481481481) and maximum
  sensitivity 3 for the design with mass 1/3 at -1, 0, 1; a non-optimal design
  fails the certificate; the multiplicative algorithm on a 21-point grid puts
  mass within 0.02 of 1/3 at each support point (220 iterations, maximum
  sensitivity 3.00296 at tolerance 1e-3); unit noise matches the classical
  design; a straight line gives maximum sensitivity 2; condition-dependent
  noise passes the certificate and moves weight away from noisy ends.
- FX-12-COPT-CALIBRATION: variance factor 1.36 for equal weights and 1.0 at
  masses 0.2 and 0.8, `det M = 0.64`, numerical minimizer 0.8 over
  (0.01, 0.99), no random design below 1, the iteration recovers 0.2 and 0.8
  on the two end points and reaches the bound 1 on a grid.
- Calibration allocation: `k = 0` reproduces the shared-offset gain; the
  gain about theta equals the joint gain of (theta, b) minus the gain of b
  given theta; calibration alone gives 0 and adds after a reading; the search
  equals an independent enumeration, rejects before scoring and is
  deterministic.

References: [REF-LINDLEY-1956], [REF-PUKELSHEIM-2006],
[REF-KIEFER-WOLFOWITZ-1960], [REF-NEMHAUSER-WOLSEY-FISHER-1978],
[REF-PUKELSHEIM-RIEDER-1992].
