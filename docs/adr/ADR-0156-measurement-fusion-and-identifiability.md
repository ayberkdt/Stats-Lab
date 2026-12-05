# ADR-0156: Measurement fusion, covariance intersection and identifiability checks

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 11 of the measurement roadmap asks for estimates from several
sensors or calibrations to be combined without claiming more than the data
support, and for the confounding of a sensor offset with a physical intercept
to be detected before an inverse problem is solved. The Kalman filters of
`inverse.filtering` and the observation laws of `inverse` exist, but `inverse.filtering` is
layer 6 and `measurement` is layer 5, so the Kalman baseline cannot be
imported from it. The roadmap asks that no independent filtering or sampling
engine is built; this change adds only the small kernels that the fixtures
exercise and the checks that sit in front of the existing engines.

## Decision

1. **New module `measurement.estimation.fusion` (layer 5)**, standard library and
   `uncertis.numerics.linalg` only:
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
4. **No import from `inverse.filtering`.** The scalar steady state is re-derived in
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

## Amendment 2026-12-02: GLS fusion, consistency checks, NIS/NEES and nuisance elimination

### Context

The first part of work package 11 fused independent estimates and reported
the rank of a Jacobian. It left four items open: the best linear unbiased
estimate from correlated measurements with its consistency statistic, the
detection of a sensor that disagrees with the others, consistency tests of a
Kalman filter, and the elimination of nuisance parameters from an
information matrix.

### Decision

1. **New module `measurement.estimation.consistency` (layer 5)**, standard library,
   `uncertis.numerics.linalg`, `uncertis.stats.inference` (chi-square tail) and
   `uncertis.uq` (source graphs) only; `fusion.py` is not changed.
   - `gls_fusion` and `gls_fusion_from_source_graph`: BLUE of one or several
     quantities with a full covariance, given as a dense matrix or any
     `CovarianceLike` (including `LowRankPlusDiagonalCovariance` and the
     covariance of a source graph), with the weights, residuals, the
     chi-square statistic with `n - p` degrees of freedom, its upper-tail
     probability and the Birge ratio [EQ-MEAS-FUS-007]. The reported
     covariance is the one of the model; the Birge-scaled covariance is a
     separate field. The covariance that an estimator using only
     `diag(S)` would claim, and its true covariance under `S`, are returned
     so that a shared error is visible instead of averaged away. A singular
     covariance or a non-estimable quantity raises `ValueError`.
   - `screen_inconsistent`: normalized residuals and a leave-one-out
     statistic, both standard normal under the model [EQ-MEAS-FUS-008]. The
     decision threshold is an argument; the default is the two-sided
     Bonferroni normal quantile for a stated `alpha`, and the result carries
     the threshold and the rule that produced it. A shift shared by all
     measurements is absorbed by the estimate and cannot be flagged.
   - `linear_kalman_filter`, `nis_statistics`, `nees_statistics`,
     `nis_test`, `nees_test`, `normalized_statistics_test`,
     `chi_square_quantile`: a local time-invariant filter in Joseph form
     (`inverse.filtering` is layer 6 and is not imported), the statistics, and the
     two-sided chi-square bounds of their average [EQ-MEAS-FUS-009]. The
     quantile is found by bisection on `stats.inference.chi_square_sf`. The bounds
     assume independent statistics; the lag-1 autocorrelation and an AR(1)
     effective sample size are reported, and an effective sample size can be
     passed, but it is never applied silently.
   - `eliminate_nuisance`: the Schur complement of an information matrix,
     the marginal covariance, its eigenvalues, and the discrepancy against
     the corresponding block of the inverse of the full matrix
     [EQ-MEAS-FUS-010]. A singular effective information returns no
     marginal covariance; a singular nuisance block is refused.
2. **Equation records** `EQ-MEAS-FUS-007` to `EQ-MEAS-FUS-010`.

### Consequences

- A shared reference or calibration stays one latent error: fifty readings
  of one reference keep the shared variance and only the independent part
  shrinks.
- The NIS/NEES test is a necessary check, not a proof; the chi-square bounds
  hold for Gaussian innovations of a linear filter with the true model, and
  NEES needs the true state, so it applies to simulations and known
  references. Nonlinear and multi-rate filters are not covered.
- The leave-one-out check is not defined for a quantity that only one
  measurement observes (reported as `nan`).
- The Birge ratio is the square root of the chi-square statistic per degree
  of freedom; the source (abstract only read) does not decide the attribution
  of the name, and no rescaling of the covariance is applied unless the
  caller reads the scaled field.
- Not started: robust mixtures for outlying sensors, asynchronous and
  dropout updates, state-dependent noise, smoothing, the posterior-sensitivity
  and likelihood-informed-subspace items, and the thermal inverse adapter.

### Verification evidence

- FX-02-SHARED-REF (reused): covariance `[[5, 4], [4, 5]]` gives a BLUE
  variance `4.5` (relative 1e-12), the diagonal-only claim `2.5`, the true
  variance of the diagonal-only estimator `4.5`, the variance of the
  difference `2` and `Q = 2`; the same fit from the source graph and from a
  `LowRankPlusDiagonalCovariance`; fifty readings of the reference give
  `4 + 1/50` (relative 1e-12).
- Two correlated measurements: BLUE weights and variance equal the closed
  forms at relative 1e-12; `S = I` equals the ordinary least squares line
  (intercept, slope, slope variance, residual sum of squares) at relative
  1e-12.
- FX-11-OFFSET-CONFOUNDING: with the anchor, `J'J = [[5, 5], [5, 6]]`, the
  Schur complement for the intercept is `5 - 25/6` and its variance `1.2`,
  equal to the GLS variance of the same design (relative 1e-12); without
  the anchor the effective information is below 1e-12 and no marginal
  covariance is returned. A 4 x 4 positive-definite matrix with two kept
  parameters: Schur marginal equals the inverse block at relative 1e-12.
- FX-11-KF-STEADY: the local filter after 120 steps gives prior variance,
  innovation variance `prior + 1` and posterior variance `0.1809975124` at
  relative 1e-9 and 1e-10 against the closed form.
- Seeded Monte Carlo (independent checks): 3000 runs of five measurements
  with a shared error of variance 4 and noise variance 1 give a mean
  chi-square of 3.9567 against 4 (MCSE 0.0516) and an estimator variance of
  4.379 against the claimed 4.2; 400 independent runs of a correct scalar
  filter give NEES means 1.061, 0.977 and 0.821 at steps 10, 20 and 40, all
  inside the 99.9 % bounds `[0.784, 1.249]` (a separate 4000-run check at
  step 40 gives 0.9969 with standard error 0.0224); the filter with the
  process variance divided by 20 gives 7.93 and fails; the time-average NIS
  of 3000 steps is 1.0105 inside `[0.917, 1.087]` for the correct filter
  and 1.4466 outside for the mismatched one.
