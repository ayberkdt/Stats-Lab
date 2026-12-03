# ADR-0332: A cubic term per channel in the matrix-gain calibration

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.calibration_matrix_gain` fits `y = G x + b` to reference
standards and inverts a new reading with a first-order covariance.
`measurement.calibration_gain_extended` added a quadratic term per channel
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

1. **New module `measurement.calibration_gain_cubic` (layer 5)**, standard
   library only, using `measurement.calibration_gain_extended`,
   `measurement.calibration_matrix_gain` and `probstat.linalg`. It changes no
   existing module; the public names are exported from `probstat.measurement`.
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
   its stopping rule (scaled step below the tolerance, or stalled below 1e-7
   for three iterations) are those of the quadratic inverse, written again
   here because that loop is bound to the quadratic fit class.
5. **Several roots** ([EQ-MEAS-CAL-102]): a grid over the calibrated range
   (41 points per quantity by default, reduced so that the grid has at most
   20000 points, no scan above nine quantities), Newton from the linear start
   and from the best six grid basins, the converged runs at which the matrix
   `A` is positive definite, merged and restricted to the range. The roots of
   equal fit are reported: the estimate is the one nearest the start (the
   linear inverse, or a stated start), the others are `alternatives`, local
   minima of larger objective are `worse_minima`, `unique` is true only if the
   scan ran and found no other equally good root, `in_range` is false when no
   root lies in the range, and `note` states the case.
6. **No coverage-study function.** The simulation of the covariance is in the
   tests, with fixed seeds, and not in the public API.

## Consequences

- The returned covariance is first order at the returned root and says
  nothing about the other roots; when roots differ the uncertainty of the
  estimate is not that of a single normal variable, and the rule that picks
  the root nearest the linear start is a convention, not a claim that it is
  the true one. A caller who knows the intended branch passes `start`.
- The scan finds the roots whose basins the grid separates. Two roots closer
  than one grid cell, or more basins than `n_starts`, can be missed, and a
  root outside the calibrated range is not searched for; `unique` reports the
  outcome of the search, not a proof. The scan costs one evaluation of the
  model per grid point (41 for one quantity, 1681 for two, 19683 at the
  largest grid for three) plus up to seven Newton runs.
- The rank threshold refuses designs whose smallest pivot is at or below
  1e-12, a rule chosen here (the Gram matrix of unit-norm columns then has a
  condition number of at least 1e12 and the normal equations lose that many
  digits); a polynomial design on a range far from zero has small pivots, for
  example 1.4e-6 for a line, a cube and an offset on 13 equally spaced
  standards from 10 to 11, accepted but poorly conditioned, and centring the
  reference vectors raises them. The pivot depends on the column order (gain,
  quadratic, cubic, offset).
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
- Inverse prediction against central differences of the Newton solution:
  parameter Jacobian 7.4e-10 and reading Jacobian 2.5e-12 (`p = q = 2`),
  8.4e-10 and 7.6e-12 (`p = 3`, residual up to 0.0053), covariance 6.8e-11 and
  2.1e-11; closed variance of a scalar cubic 5.4e-20 at 1.156e-4.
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
- Eight injected defects (the cubic Hessian dropped, a doubled gradient, a
  dropped last monomial, a wrong sign in the implicit-function column, the
  farthest root returned, the reading covariance dropped, the rank check
  disabled, a wrong factor in the coefficient covariance) each made at least
  one test of the file fail.
