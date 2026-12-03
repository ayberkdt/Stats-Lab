# ADR-0337: A covariance estimated for each standard in the matrix-gain calibration

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.calibration_matrix_gain` fits `y = G x + b + e` with one error
covariance `Sigma_e`, stated or pooled from the residuals, and
`measurement.calibration_gain_extended` adds weights and errors in the
references. Standards that are read several times often differ in spread
(a reading near the top of the range is noisier than one near zero), and a
single `Sigma_e` then weights them wrongly. The ledger listed a covariance
estimated separately for each standard among the things not started.

No source was read for this change. The sample moments of normal replicates,
the weighted normal equations and Box's likelihood-ratio statistic for equal
covariances with its correction factor and chi-square reference (the last
written from memory) are classical and are labelled as not read. The
generalized-least-squares form on the standard means, the coefficient
covariance with the weights taken as known, the inverse prediction from the
mean of several readings, the refusal rule for a singular covariance and the
coverage study are derived here and checked by independent routes in the
tests.

## Decision

1. **A new module `measurement.calibration_separate_covariance` (layer 5)**,
   standard library only, that reuses
   `measurement.calibration_matrix_gain.matrix_gain_inverse_prediction`
   without changing it:
   - `separate_covariance_fit` and `SeparateCovarianceFit`: each standard `j`
     read `r_j` times gives the mean and the sample covariance `S_j` (divisor
     `r_j - 1`); the stacked gain and offset solve the weighted normal
     equations with `W_j = (S_j / r_j)^-1` [EQ-MEAS-CAL-110],
     [EQ-MEAS-CAL-111]. Options: stated covariances (known weights, one
     replicate allowed) and `pool` (every `S_j` replaced by the pooled
     covariance);
   - `equal_covariance_test` and `EqualCovarianceTest`: the likelihood-ratio
     statistic with its correction factor and chi-square reference
     [EQ-MEAS-CAL-113];
   - `separate_gain_inverse_prediction`: the inverse prediction from one
     reading or the mean of `m` readings, with a stated or estimated
     covariance of the readings [EQ-MEAS-CAL-112];
   - `separate_covariance_coverage_study` and
     `SeparateCovarianceCoverageStudy`: seeded coverage of the Wald region
     of the coefficients, of the region of the inverse prediction and the
     ratio of the true to the stated variance [EQ-MEAS-CAL-114].
2. **The weights are estimated and the covariance says so.** The returned
   `covariance` is `(sum Z' W Z)^-1`, which treats the weights as known; it
   understates the variance of the estimate when the `r_j` are small, and
   `weights_estimated` is true. No correction for the estimated weights is
   derived. The region of the inverse prediction uses the chi-square
   reference (`dof` 0), which inherits the understatement.
3. **Refusals.** A standard with `r_j - 1 < p` has a singular `S_j` and is
   refused with a message that says so; a covariance whose squared Cholesky
   pivot of some channel is at most `1e-12` times its variance is refused as
   numerically singular. With `pool` only the pooled matrix must be positive
   definite. NaN, infinite, ragged and overflowing inputs raise `ValueError`.
4. **Pooling is the user's decision, with a test offered.** `equal_covariance_test`
   is provided because its arithmetic is checked independently and its level
   was measured; the fit never pools by itself.

## Consequences

- The coefficient covariance of the default fit is too small for few
  replicates (below). A correction of that covariance for the estimated
  weights, and a finite-sample reference for the region of the inverse
  prediction, are not provided.
- Pooling with unequal true covariances is inconsistent: the stated
  covariance is wrong at any replicate count (below). A non-rejection of the
  equal-covariance test does not prove equality.
- The test of equal covariances assumes normal replicates and its level was
  measured only at the sizes below.

## Verification evidence

No roadmap fixture covers this package. Tests in
`tests/test_measurement_calibration_separate_covariance.py` (34 tests):

- equal stated covariances (two channels, two quantities, nine standards, five
  replicates) against `matrix_gain_fit` with error covariance `S / r`, and
  identical estimated sample covariances against the same fit, at relative
  1e-12 and 1e-9 respectively; noise-free means recover `G` and `b` to 1e-11;
- stated covariances `Sigma_j / r_j` on the means against `per_standard_gain_fit` of
  `measurement.calibration_gain_readings` (relative 1e-12);
- the coefficients and the covariance against a dense solve with explicit
  design matrices, closed-form 2 by 2 inverses and Gaussian elimination for
  unequal `r_j` (4 to 7) and spreads (0.05 to 0.4), pooled and separate, for
  `q = 1` and `q = 2` (relative 1e-9 and 1e-8); the closed-form weighted line
  for stated covariances with one replicate (relative 1e-12);
- two injected defects each fail a test: dropping the factor `r_j` of the
  weights fails the dense-solve test, and dividing the scatter by `r_j` instead
  of `r_j - 1` fails the equal-covariance test;
- the inverse prediction against central differences of a solver written in
  the test for `p = q = 2` and `p = 3`, `q = 1` (covariance, relative 1e-6),
  the stated and the estimated covariance of `m = 5` readings against the
  direct call (relative 1e-10);
- the equal-covariance statistic against the scalar variance formula and 2 by 2
  determinants, a zero statistic for identical sample covariances, rejection
  for spreads differing by a factor of 8 and the level within 4 Monte Carlo
  standard errors of 0.05;
- refusals for fewer than `p + 1` replicates, a rank-one pair of channels,
  NaN, infinity, ragged rows, a count mismatch, a flat design, readings of
  1e300 and 1e-300, a singular pool and incompatible options.

Measured by seeded simulation (a scratch script calling
`separate_covariance_coverage_study` with seed 11 and 2000 replications on
`y = 2 x + 0.5`, standards 0 to 5, standard deviations 0.05, 0.1, 0.2, 0.4,
0.8, 1.6, a new reading at `x = 2.5` with variance 0.01), nominal 0.95:

| replicates `r` | known weights | estimated weights | slope variance ratio | offset variance ratio | pooled (wrong) |
| --- | --- | --- | --- | --- | --- |
| 3 | 0.9545 | 0.532 | 4.98 | 2.03 | 0.775 |
| 5 | 0.945 | 0.7465 | 2.07 | 1.28 | 0.802 |
| 10 | 0.9415 | 0.871 | 1.34 | 1.07 | 0.8385 |
| 30 | 0.95 | 0.930 | 1.07 | 1.02 | 0.8615 |

The Monte Carlo standard error is 0.005 to 0.011. The coverage of the region of
the inverse prediction with estimated weights is 0.825, 0.911, 0.942 and 0.958
against 0.9445, 0.947, 0.948 and 0.96 with known weights. The known-weight
coverage is anchored to the nominal level (the Wald region is exact) and is
checked in the test at 4 standard errors; the estimated-weight and pooled
windows in the test are regression guards of the simulation, not theorems.

Level of the equal-covariance test at 0.05 for equal normal covariances (2000
replications, seed 5, standard error 0.0049; scratch script calling
`equal_covariance_test`): 0.035 for `(p, n, r)` = (1, 4, 3), 0.0495 (1, 4, 5),
0.0525 (1, 6, 10), 0.051 (2, 4, 4), 0.052 (2, 4, 6), 0.059 (2, 4, 10) and
0.0545 (2, 6, 15); at 0.01 the rates were 0.0045, 0.008, 0.0095, 0.0145,
0.0105, 0.012 and 0.0105. The rejection rate for standard deviations in the
ratio 1 : 1.5 : 2 : 3 with `(p, n, r)` = (1, 4, 10) was 0.779 at 0.05 and
0.543 at 0.01 (1000 replications, seed 6).
