# ADR-0156: Measurement fusion, covariance intersection and identifiability checks

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 11 of the measurement roadmap asks for estimates from several
sensors or calibrations to be combined without claiming more than the data
support, and for the confounding of a sensor offset with a physical intercept
to be detected before an inverse problem is solved. The Kalman filters of
`filtering` and the observation laws of `inverse` exist, but `filtering` is
layer 6 and `measurement` is layer 5, so the Kalman baseline cannot be
imported from it. The roadmap asks that no independent filtering or sampling
engine is built; this change adds only the small kernels that the fixtures
exercise and the checks that sit in front of the existing engines.

## Decision

1. **New module `measurement.fusion` (layer 5)**, standard library and
   `probstat.linalg` only:
   - `fuse_independent` and `FusionResult`: information-form fusion
     `P = (sum P_i^-1)^-1` [EQ-MEAS-FUS-001]; the result states that it
     assumes independent errors;
   - `covariance_intersection` and `CovarianceIntersection`: two estimates
     with unknown cross-correlation, `P^-1 = w P1^-1 + (1 - w) P2^-1`, the
     weight minimizing the trace or the log-determinant, and the covariance
     that independent fusion would have claimed, for comparison only
     [EQ-MEAS-FUS-002], [EQ-MEAS-FUS-003];
   - `random_walk_steady_state`, `random_walk_riccati`,
     `simulate_random_walk_filter`: the closed form, the Riccati iteration
     and a seeded simulated filter with a batch-means standard error, for a
     random walk in white noise [EQ-MEAS-FUS-004];
   - `identifiability_report`, `fisher_information`,
     `offset_intercept_jacobian`: singular values, rank and null directions
     of a whitened, parameter-scaled Jacobian, the Gaussian Fisher
     information, and the design of an offset-versus-intercept model with an
     optional calibration anchor [EQ-MEAS-FUS-005], [EQ-MEAS-FUS-006].
2. **The weight is found by bisection on the derivative.** Both objectives
   are convex in the weight, so the root of the (monotone) derivative, or the
   endpoint where it keeps one sign, is the global minimum. A flat objective
   returns `0.5`.
3. **The verdict of the identifiability report is local.** The report names
   its scope `local`; full rank at one parameter value is not global
   identifiability, and a nonzero singular value is not detectable signal.
   The default threshold is `max(m, n) 2^-52` relative to the largest
   singular value, and a caller whose Jacobian carries finite-difference
   error must pass a threshold justified by that error.
4. **No import from `filtering`.** The scalar steady state is re-derived in
   the measurement module; [EQ-FILT-KF-005] is the general matrix form.

## Consequences

- Not started: BLUE/GLS with a shared covariance (FX-02-SHARED-REF is
  covered by the work package that owns it), detection of inconsistent
  sensors by whitened residuals, NIS/NEES consistency checks, multi-rate
  fusion with bias, drift and dropout, a shared observation-aware inverse
  interface, the Schur complement for nuisance elimination, profile
  likelihood adapters, simulation-based calibration, the thermal and
  structural adapter, and the decomposition into calibration and physical
  discrepancy.
- Covariance intersection is conservative: its covariance is larger than the
  independent one by construction (a factor of 2 for the fixture), and it is
  consistent only under the assumptions of the source; the source was read
  at the abstract level only, so no proof is reproduced here.
- The offset anchor resolves one direction. It does not make a
  Kennedy-O'Hagan discrepancy term identifiable, and the sensitivity of the
  physical parameter to the discrepancy prior is not computed.
- The simulated filter error is an independent check, not an expected value;
  its seed and number of steps are arguments.

## Verification evidence

- FX-11-COV-INTERSECTION: `P1 = diag(1, 4)`, `P2 = diag(4, 1)`, trace
  objective: weight `0.5` (within 1e-12), `P_CI = 1.6 I` and
  `P_if_independent = 0.8 I` to relative 1e-12; the log-determinant gives the
  same weight; an asymmetric pair has its weight objective at or below the
  minimum over a grid of 1001 weights.
- FX-11-KF-STEADY: `q = 0.04`, `r = 1`: prior variance 0.2209975124, gain
  0.1809975124 and posterior variance 0.1809975124 to half a unit of the
  last stored digit and to relative 1e-12 against the formula; the Riccati
  iteration from starts 0.01, 1 and 100 agrees to 1e-12; a seeded run of
  200000 steps gives an error variance of 0.178903 with a batch-means
  standard error of 0.001278, within 4 standard errors of the theory (the
  stored 0.1802 is inside the same band).
- FX-11-OFFSET-CONFOUNDING: without the anchor the singular values are
  3.16228 and 1.57009e-16 (the second is roundoff and is tested only as
  below 1e-15), rank 1; with the anchor 3.24422 and 0.689248, rank 2, and
  `J'J = [[5, 5], [5, 6]]`. The null direction is `(1, -1)/sqrt 2` (checked
  against `J v = 0`); the stored `null_direction` `(0.707107, 0.707107)` is
  the direction of the largest singular value, not of the null space, and
  disagrees with the independent check recorded in the same fixture.
