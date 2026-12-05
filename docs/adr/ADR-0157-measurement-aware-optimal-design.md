# ADR-0157: Measurement-aware information gain and optimal designs

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

The classical designs of `measurement.design.optimal.classical` assume independent observations
with one noise variance, and the Bayesian designs of `measurement.design.bayesian.expected_gain`
assume known Gaussian noise. Work package 12 of the measurement roadmap asks
for designs scored with the observation chain: a bias shared by all readings
that caps what repetition can deliver, a noise level that depends on the
condition or on the parameter, and calibration readings that inform the bias
but not the physical parameter directly. It also asks for optimality
certificates that can be checked, and a case study of calibration budget
against new observations.

## Decision

1. **New module `measurement.design.metrology.gain` (layer 5), standard library
   only.** It imports `measurement.design.optimal.classical`, `measurement.design.bayesian.expected_gain`, `numerics.linalg` and
   `core`, all at or below the layer of `measurement.design`, so no upward
   dependency is introduced. `measurement.*` is not imported: the module
   needs no record types from the measurement slice, and the same-layer
   import would couple two experimental slices for no gain. A
   `measurement.design` module would have had to reimport the whole
   `measurement.design.optimal.classical` API; the existing design package is the natural home.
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

## Amendment: quantized information, nuisance elimination, budgeted and sequential design

- Date: 2026-12-02

### Context

The first implementation left four items of work package 12 open: the Fisher
information of a quantized observation, the elimination of nuisance
parameters, exact designs under a cost budget and adaptive choice of the
next measurement.

### Decision

1. **New module `measurement.design.metrology.budgeted_sequential` (layer 5), standard library
   only.** It reuses `measurement.design.bayesian.expected_gain.linear_gaussian_information_gain`,
   `measurement.design.optimal.classical` (`ExactDesign`, `d_efficiency`),
   `measurement.design.metrology.gain.MeasurementAwareDesignProblem` and `numerics.linalg`.
   As in the first decision, `measurement.*` is not imported: the quantized
   information is computed from the code probabilities directly (the same sum
   as `measurement.signal.instruments.Quantizer.fisher_information`, which the
   tests use as an independent check).
2. **Quantized Fisher information** (EQ-MEAS-DES-007): the exact sum
   `sum_k (dP_k / dmu)^2 / P_k` over the codes of a uniform quantizer with
   optional saturation, and its ratio to `1 / sigma^2`. Without clipping the
   sum covers `mu +- 40 sigma`; more than two million codes are refused.
3. **Nuisance elimination** (EQ-MEAS-DES-008, EQ-MEAS-DES-009): the Schur
   complement with an optional prior precision for a singular nuisance block
   (a singular block without a prior is an estimability error, not a silent
   pseudo-inverse), and the joint and physics-only information gain of a
   linear-Gaussian model with the closed form `1/2 ln(1 + n (v + s) / r)` for
   a shared offset.
4. **Budgeted exchange** (EQ-MEAS-DES-010): `n` runs, a cost per candidate and
   a budget. The start is a greedy forward construction that always leaves
   enough budget for the remaining runs at the cheapest candidate, or a
   user-supplied feasible exact design; best-improvement point exchange keeps
   the cost within the budget. The result carries a cost record and the
   D-efficiency against the unconstrained approximate optimum from
   `MeasurementAwareDesignProblem.d_optimal`.
5. **Sequential design** (EQ-MEAS-DES-011): the next point maximizes
   `1/2 ln(1 + a' S a / s)` on the current posterior; the update is the
   rank-one Kalman step; the simulation uses `random.Random(seed)` for the
   readings only.

### Consequences

- The efficiency is measured against an optimum that ignores the budget and
  integer runs, so it is a lower bound on how well the budget could be
  spent, not the efficiency against the best affordable exact design. The
  reference is computed to the tolerance of the multiplicative algorithm, so
  the reported efficiency can exceed one by about `1e-6` (1.0000003 for the
  quadratic model with an ample budget).
- The exchange is a local search; on the five-point grid of the tests it
  reaches the global optimum found by enumeration, which is not guaranteed in
  general.
- The sequential rule is myopic: it maximizes the gain of the next reading
  only, scores all parameters together (no goal contrast) and, because the
  posterior covariance does not depend on the readings, selects the same
  points for every seed and truth in a linear-Gaussian model. Nonlinear
  models, goal-oriented criteria and Monte Carlo estimators of the expected
  information gain remain open in work package 12.
- The quantized information is for Gaussian noise before a uniform
  quantizer; other noise laws and non-uniform codes are not covered.

### Verification evidence

`tests/test_measurement_design_ext.py`, with fixture IDs in the test names:

- FX-04-ADC: code probabilities 3.397673125e-06, 0.002299868459,
  0.1193692384, 0.5697899567, 0.3085375387; quantized information
  2.171342016 (computed 2.171342016), analog 2.777777778, ratio 0.7816831257
  (computed 0.781683126); equal to `Quantizer.fisher_information` at relative
  1e-12 and to a central-difference evaluation of the code probabilities
  within 1e-6; the ratio stays at most one for several steps, offsets and
  means; `1 - ratio` agrees with `h^2 / 12` within 1 percent for steps 0.1
  and 0.01 and the ratio falls from 0.99999 (step 0.01) to 0.754 (step 2)
  at `mu = 1.2`, `sigma = 1`.
- FX-12-EIG-SHARED-OFFSET: physics-only gain with a nuisance offset
  0.6496414921, 0.9521187263 and 1.056482117 for 1, 5 and 20 readings; the
  joint gain `1/2 ln(1 + n (v + s) / r)` (0.852374, 1.578500, 2.255430)
  equals the matrix formula at relative 1e-12, exceeds the limit
  1.098612289 for large `n`; the chain rule joint = physics-only + gain about
  the nuisance given theta holds for a two-by-two model.
- Schur complement: inverse equals the block of `I^-1` at 1e-12 for four
  interest sets of a 4 by 4 matrix; runs at 0, 1, 2 give slope information 5
  reduced to 2 (fraction 0.4); a singular nuisance block is rejected and
  accepted with a prior precision.
- FX-12-DOPT-QUADRATIC: six runs with an ample budget give counts 2, 2, 2 at
  -1, 0, 1 with `det M = 0.1481481481` (4/27) and efficiency 1 within 1e-5;
  with costs `1 + 2 |x|` a budget of 9 gives efficiency 0.4127 and a budget
  of 12 gives 0.9086; total cost never exceeds the budget; a poor feasible
  start is improved and a converged design is a fixed point; enumeration on
  a five-point grid gives the same optimum.
- FX-12-EIG-SCALAR: the one-step gain with prior variance 4 and noise
  variance 1 is 0.8047189562; the chosen point equals the brute-force argmax
  of `linear_gaussian_information_gain` for three posteriors; the rank-one
  posterior equals the batch posterior at 1e-10; the step gains add up to the
  batch gain of the chosen rows at relative 1e-10; the same seed reproduces a
  run and different seeds give the same points; 200 simulated readings give
  a posterior mean within four posterior standard deviations of the truth.

References: [REF-LINDLEY-1956], [REF-CHALONER-VERDINELLI-1995],
[REF-FEDOROV-1972], [REF-ATKINSON-DONEV-TOBIAS-2007], [REF-PUKELSHEIM-2006],
[REF-COVER-THOMAS-2006].

