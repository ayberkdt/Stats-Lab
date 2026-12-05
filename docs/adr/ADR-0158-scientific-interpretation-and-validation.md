# ADR-0158: Scientific interpretation and validation checks

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 13 of the measurement roadmap asks for the step from calibrated
observations to a defensible scientific statement. Several classical
failures recur: a noisy regressor silently attenuates a slope, a large
p-value is read as equivalence, a pointwise band is read as a statement about
a whole curve, a prior that outweighs the data goes unreported, a significant
difference is quoted without its direction and uncertainty, and an
ill-conditioned regression is solved through the normal equations. Each has
a closed form or a certified value to check against.

## Decision

1. **New module `measurement.data.interpretation` (layer 5)**, standard library
   plus `stats.distributions`, `core` and `numerics.linalg` (layers 0 and 1), so it
   sits with the other measurement analyses and adds no new dependency
   direction:
   - `reliability_ratio`, `attenuated_slope`, `simex_extrapolate`,
     `simex_sensitivity`, `simex_slope` [EQ-MEAS-INT-001];
   - `equivalence_from_summary` [EQ-MEAS-INT-002], a summary-statistic
     counterpart of `stats.inference.testing.parametric.tost_equivalence_test`, which
     needs samples;
   - `pointwise_constant`, `simultaneous_constant`, `joint_coverage`
     [EQ-MEAS-INT-003];
   - `gaussian_update`, `prior_from_reduction_range`, `sceptical_odds_ratio`
     [EQ-MEAS-INT-004];
   - `difference_significance`, `isotope_atomic_weight`,
     `isotope_atomic_weight_uncertainty` [EQ-MEAS-INT-005];
   - `least_squares_fit` (Householder QR, SVD, and the normal equations kept
     to show their loss) and `log_relative_error` [EQ-MEAS-INT-006].
2. **The extrapolant is reported, not hidden.** SIMEX returns the extrapolant
   for degrees 1 to 3; the exact rational curve gives the true slope, no
   polynomial does.
3. **Equivalence is the interval, not the p-value.** The result carries both
   the two-sided p-value and the TOST decision, so `not_different` cannot be
   mistaken for `equivalent`.
4. **Bands use the full covariance.** The max-statistic constant is the
   empirical quantile of `max |Z(t)| / u(t)`; the covariance is factored by
   its eigen-decomposition (eigenvalues below `1e-12` of the largest are
   dropped) and the factorization is cached.
5. **Least squares never forms the normal equations by default.** Columns
   are scaled to unit norm, solved by QR, and the standard errors come from
   `(R'R)^-1`.

## Consequences

- Python's `random.Random` is used for the simulations, so the Monte Carlo
  values differ from the NumPy values of the fixtures and are compared within
  standard errors, never as expected values.
- The hydrogen example uses first-order propagation, treats the two
  materials as independent and the atomic masses as exact; the fixture's
  Monte Carlo gives the same `u` to a relative `1.6e-4`.
- Open in work package 13: the `ScientificObjective` and interpretation
  record types with Markdown and JSON reports, regression calibration beyond
  a single slope, noninferiority, functional PCA and regression, peak
  uncertainty and missing-segment studies, Kenward-Roger mixed models,
  meta-analysis wrappers, model-validation and calibration-leakage tests, and
  the R parity fixtures and further StRD datasets.
- The `least_squares_fit` accuracy depends on the conditioning of the
  problem; the LRE thresholds in the tests are the stored minima of the
  fixture, not a universal bound.

## Verification evidence

`tests/test_measurement_interpretation.py`, with fixture IDs in the test names:

- FX-13-ATTENUATION: reliability ratio 0.8, naive slope 1.6, exact
  extrapolant 2.0, quadratic SIMEX 1.941258741 (stored, matched to its last
  digit), degree-1 extrapolant 1.80753 and degree-3 1.98154; a simulated
  SIMEX fit with 4000 observations has a naive slope within 0.1 of 1.6 and a
  SIMEX slope within 0.15 of 1.94, closer to 2.0 than the naive slope.
- FX-13-NOT-EQUIVALENT: two-sided p 0.7388826804, interval (-0.3934560881,
  0.5934560881), `equivalent` false, TOST p 0.0912112.
- FX-13-SIMULTANEOUS-BAND: pointwise constant 1.959963985; with 6000
  calibration and 6000 validation draws the max constant is within four
  combined standard errors of 2.894 (computed 2.886 at 20000 draws), the
  pointwise coverage within four standard errors of 0.5724 (0.5768 at 20000
  draws), the validated coverage within four combined standard errors of
  0.95, and the independent-points case equals `erf(c / sqrt 2)^n`.
- FX-13-TN1900-E19: OR 0.471, log OR -0.7529, `u` 0.3675, z -2.049, p
  0.0203, prior -0.2554 with sd 0.1303, posterior -0.311 with sd 0.1228,
  reduction 0.267, credible interval 0.0678 to 0.424, Wald reduction 0.032
  to 0.771, prior weight 7.95 times the data.
- FX-13-TN1900-E33: atomic weights 1.0079843 and 1.0079791 (VSMOW
  1.0079817), `u` within `5e-4` relative of the stored 2.6756054e-07 and
  2.6749194e-07, difference 5.17e-06, z 13.7, the printed z 5.7 from the
  printed estimates, and the direction of the effect.
- FX-13-STRD-LONGLEY: 16 observations, 7 parameters; scaled QR reaches a
  minimum LRE of 11.38 in the coefficients, 12.65 in their standard errors
  and 12.73 in the residual standard deviation; scaled SVD 11.45 in the
  coefficients; the normal equations reach 6.98, more than three digits below
  QR.
