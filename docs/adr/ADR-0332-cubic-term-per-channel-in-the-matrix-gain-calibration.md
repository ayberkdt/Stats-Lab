# ADR-0332: A cubic term per channel in the matrix-gain calibration

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.calibration.calibration_matrix_gain` fits `y = G x + b` to reference
standards and inverts a new reading with a first-order covariance.
`measurement.calibration.calibration_gain_quadratic` added a quadratic term per channel
(ADR-0280), fitted by least squares on an augmented design and inverted by
Newton iteration; its record names cubic or higher terms as not covered. An
instrument whose response bends twice, or whose quadratic correction is not
enough over a wide range, needs a cubic term. A cubic in one channel can also
be non-monotone, so a reading can be produced by more than one reference
vector, which a quadratic-only inverse does not report.

No source was read for this change. Every formula is derived here and checked
by an independent route in the tests. Ordinary least squares on an augmented
design, Newton's method on a stationarity condition and the implicit-function
theorem are classical and were not read for this change. The rank threshold
of the design and the scan rules are choices made here, not results.

## Decision

1. **New module `measurement.calibration.calibration_gain_cubic` (layer 5)**, standard
   library only, using `measurement.calibration.calibration_gain_quadratic`,
   `measurement.calibration.calibration_matrix_gain` and `uncertis.numerics.linalg`. It changes no
   existing module; the public names are exported from `uncertis.measurement`.
2. **Model.** `y = G x + Q(x) + C(x) + b + e` with `Q_j` a sum over a stated
   list of index pairs and `C_j(x) = sum_s d_js x_a x_b x_c` over a stated list
   of index triples `a <= b <= c`, the same lists for every channel and
   unknown coefficients that differ by channel. `full_cubic_terms(q)` lists
   every triple and `cube_terms(q)` the pure cubes.
3. **Fit** (`cubic_gain_fit`, `CubicGainFit`, [EQ-MEAS-CAL-100]): linear least
   squares on the design `(x, monomials, 1)` with covariance
   `Se kron (X'X)^-1`, `Se` stated or estimated from the residuals. The
   columns are scaled to unit norm and the Cholesky pivot of each column of
   the Gram matrix (the squared sine of its angle to the span of the earlier
   columns) must exceed `rank_tolerance`, default 1e-12; otherwise the design
   is refused, which is how too few distinct standards for the terms is
   reported. The smallest pivot is returned. The fit keeps the calibrated
   range of every quantity. With no cubic term it equals `quadratic_gain_fit`
   and `as_quadratic_fit` returns that object.
4. **Inverse prediction** (`cubic_gain_inverse_prediction`, `CubicGainInverse`,
   [EQ-MEAS-CAL-101]): Newton iteration on the weighted least-squares
   condition with the Hessians of the quadratic and cubic monomials from one
   general formula, and the implicit-function covariance
   `Jt cov(theta) Jt' + M Se0 M'` at the returned root. The Newton loop and
   its stopping rule (step below the tolerance, or stalled below 1e-7 for three
   iterations) are those of the quadratic inverse, written again here because
   that loop is bound to the quadratic fit class, except that the step is
   measured per quantity in units of the calibrated width (the quadratic
   inverse divides by `max(1, |x|)`, which depends on the units of `x`).
5. **Several roots** ([EQ-MEAS-CAL-102]): a grid over the calibrated range
   (41 points per quantity by default, reduced so that the grid has at most
   20000 points, no scan above nine quantities), Newton from the linear start
   and from the best six grid basins, the converged runs at which the matrix
   `A` is positive definite, merged (within the larger of 1e-6 of the range
   and 1e3 times the tolerance) and restricted to the range. Two runs have
   equal fit when their objectives differ by at most four times the sum of
   their error bounds (the bound of the objective computed from the rounding
   of each residual component and the remaining error of the last Newton
   step: the square of the last scaled step, assuming quadratic convergence,
   so the bound is at rounding level for the default tolerance and grows as
   the tolerance squared when it is loosened),
   not by a fraction of the size of the readings, so a root worse by a
   chi-square of 15.7 is never equal whatever the offset. The estimate is the
   equal-fit point nearest the start (the linear inverse, or a stated start),
   the others are `alternatives`, local minima of larger objective are
   `worse_minima`, among equal-fit runs those that reproduce the reading are
   preferred, `reproduces_reading` says whether a converged run has a residual
   within its error bound (for `p = q` a minimum with a non-zero residual is not a
   root), and `in_range` is false when no run lies in the range. `unique` is
   true only when the scan ran, the estimate is in range and converged, there
   is no alternative, Newton was started from every grid basin
   (`grid_basins <= scan_starts`), every run converged, the grid has at least
   five points per quantity (so never for `q` of 7 to 9) and the estimate
   reproduces the reading for `p = q`; `note` states each condition that
   fails.
6. **No coverage-study function.** The simulation of the covariance is in the
   tests, with fixed seeds, and not in the public API.

## Consequences

- The returned covariance is first order at the returned point and says
  nothing about the other roots; when roots differ the uncertainty of the
  estimate is not that of a single normal variable, and the rule that picks
  the root nearest the linear start is a convention, not a claim that it is
  the true one. A caller who knows the intended branch passes `start`.
- The scan finds the roots whose basins the grid separates. Two roots closer
  than one grid cell can be missed, and a root outside the calibrated range
  is not searched for; `unique` reports the outcome of a search that was
  complete in the listed senses (all basins started, all runs converged, at
  least five grid points per quantity), not a proof. When the grid has more
  basins than `n_starts` the result says so and `unique` is false. The
  constants of the rules (16, 4, 5, 1e-6, 1e3, 1e-9) are choices made here.
  The scan costs one evaluation of the model per grid point (41 for one quantity, 1681 for two, 19683 at the
  largest grid for three) plus up to seven Newton runs.
- The rank threshold refuses designs whose smallest pivot is at or below
  1e-12, a rule chosen here (the Gram matrix of unit-norm columns then has a
  condition number of at least 1e12 and the normal equations lose that many
  digits); a polynomial design on a range far from zero has small pivots, for
  example 1.4e-6 for a line, a cube and an offset on 13 equally spaced
  standards from 10 to 11, accepted but poorly conditioned, and centring the
  reference vectors raises them. The pivot depends on the column order (gain,
  quadratic, cubic, offset).
- The tolerance of the cubic inverse is in units of the calibrated width of
  each quantity, and that of `quadratic_gain_inverse_prediction` is relative
  to `max(1, |x|)`; the two agree to 1e-10 in the tests where the range is of
  order one but a tolerance passed to both does not mean the same step.
- `quadratic_gain_inverse_prediction` is unchanged and still returns the
  Newton root nearest the linear start without a scan; the new inverse
  reports more but costs more.
- Not covered: a different set of terms for each channel, terms of degree
  four or higher, errors in the reference vectors of a model with a cubic
  term, an interval for the inverse that is not first-order ellipsoidal, a
  coverage-study function, and a search outside the calibrated range.

## Verification evidence

`tests/test_measurement_calibration_gain_cubic.py` (no roadmap fixture; all
numbers were produced by the test module and its helper scripts in this run):

- No cubic term: the fit equals `quadratic_gain_fit` (gain 2.0e-16, quadratic
  coefficients 2.6e-15, covariance 2.0e-15 stated and 2.2e-15 estimated,
  design inverse 1.9e-15, offsets 1.1e-16; three channels, 30 standards) and
  the inverse equals `quadratic_gain_inverse_prediction` (estimate 1.1e-16,
  covariance 5.3e-16, both Jacobians 4.6e-16, with the scan off and on).
- Noise-free cubic data are recovered to 4.4e-15 on every coefficient for two
  and three channels, and the true vector to 3.4e-15 and 2.8e-15.
- The normal equations solved by a Gaussian elimination in the test agree
  with the fit to 4.4e-15 (coefficients), 3.0e-15 (design inverse) and
  3.0e-15 (covariance).
- The coefficient covariance against 500 seeded replications (two channels,
  20 coefficients): largest standardised gap 1.99 for a mean, 1.76 for a
  variance and 2.67 for a covariance, asserted below 4.5.
- Inverse prediction against central differences (step 1e-5) of the solution
  found by a solver written in the test (hand-written features, Newton on a
  finite-difference Jacobian of the stationarity condition; the solution
  agrees with the module's to 0.0 and 1.1e-16): parameter Jacobian 7.3e-10
  and reading Jacobian 1.3e-11 (`p = q = 2`), 8.3e-10 and 7.6e-12 (`p = 3`,
  residual up to 0.0053), covariance 4.7e-11 and 3.1e-11; closed variance of a
  scalar cubic 5.4e-20 at 1.156e-4.
- Inverse covariance against 500 seeded replications with the fit redrawn each
  time: mean errors 1.24 and 1.10 standard errors, sample variances 1.087 and
  0.907 times the mean predicted variances (standard error 0.063).
- Roots of `x^3 - 3 x` fitted on 13 noise-free standards on [-2, 1.2]: for a
  reading of 1.9 two roots in the range (-1.17740 and -0.81140, errors 6.7e-16
  and 1.1e-15) with the third (1.98881) outside, the nearest to the start
  returned and the other reported, and a stated start selecting the other root
  (covariance 9.01e-5 against 1.156e-4); three roots on [-2, 2] for a reading
  of 0.5 (4.2e-16); one root and `unique` for a monotone cubic; a reading
  above the range flagged `in_range` false; a second local minimum of larger
  objective (0.009283 against 1.6701) reported as `worse_minima`; the grid of
  27 points per quantity for three quantities; no scan for ten.
- Refusals: nine standards for ten coefficients and ten for an estimated
  covariance, two distinct values with a cube, a zero column, non-finite
  readings, references, covariance, tolerance, start, weights and reading,
  rank thresholds outside (0, 1), index triples out of range, unordered,
  repeated, of the wrong length or not integers.
- Root-selection layer (second round, after the review): two channels with
  readings near 100 and noise scales 1e-2 and 1e-3 return the true root
  -1.17740 (error 4.8e-14) with the root at -0.81562, worse by a chi-square
  above 15, in `worse_minima`, and the same with the offset moved to 0;
  mirror minima of channels `x^3 - 3 x` and `x^2` at the reading (0, 2.2)
  have objective 4709.356 and are equal, while a gap of 1.45e-5 between them
  at the reading (1e-9, 2.2) makes the second a worse minimum; the roots
  -1.00998 and -0.98998 (0.005 of the range apart) are both reported on a
  grid of 1001 points (errors below 1.2e-14); a root 0.01 of the range beyond
  the end is outside and one 0.01 inside is in; the curve in units of 1e-8, 1
  and 1e4 gives the same roots (1e-9) and the same spread; `unique` is false
  for a reading of 30 on a monotone cubic on [-2, 2] (root 3), for
  `n_starts = 1` (3 grid basins, 1 started), for a run limited to one
  iteration and for a grid of 4 points per quantity (`q = 7`), and for the
  reading 2.001 (above the local maximum of `x^3 - 3 x`, residual 0.001, no
  root).
- Injected defects, each making at least one test of the file fail (the
  failing test is named after the change): the cubic Hessian dropped, a
  doubled gradient, a dropped last monomial, a wrong sign in the
  implicit-function column, the farthest root returned, the reading
  covariance dropped, the rank check disabled and a wrong factor in the
  coefficient covariance (first round); the equal-fit factor 4 changed to
  4e6 and to 1e-3, the rounding term 16 changed to 0, the merge threshold
  1e-6 changed to 1e-2, the range margin 1e-9 changed to 0.2, the minimum
  grid points 5 changed to 3, the step scale replaced by `max(1, |x|)`, and
  each of the four conditions of `unique` removed in turn (second round).
  Third round: the step term of the bound was first order, so a loose
  tolerance returned a non-root; it is now second order (tests at
  tolerance 1e-6 with `p = q` and 1e-5 with two channels). The preference for
  runs that reproduce the reading was restored (it was not redundant once
  the bound depends on the run; a test with an inflated rounding term kills
  its removal), and an unconverged run no longer reproduces the reading.
