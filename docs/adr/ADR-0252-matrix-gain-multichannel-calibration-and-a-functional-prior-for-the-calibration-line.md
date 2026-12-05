# ADR-0252: Matrix-gain multichannel calibration and a functional prior for the calibration line

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.calibration.calibration_eiv` calibrates several channels against shared
standards, but each channel has its own scalar slope and offset: the indication
of a channel depends on one quantity. An instrument whose channels each respond
to several quantities (`y = G x + b + e` with a gain matrix `G`) had no
estimator for `G` and `b`, and no inverse prediction of an unknown `x` from a
new reading that carries the uncertainty of `G` and `b`. The Bayesian line of
`measurement.calibration.calibration_bayes` assumes the straight line is exact; a smooth
departure from it was not represented, so its uncertainty did not enter the
inverse prediction.

No source was read for this change. Every formula is derived here and checked
by independent routes in the tests.

## Decision

1. **A new module `measurement.calibration.calibration_matrix_gain` (layer 5)**, standard
   library only:
   - `matrix_gain_fit`: least squares for `G` and `b` from reference
     vectors and readings, with the covariance `Sigma_e kron (X'X)^-1` of the
     stacked coefficients; the error covariance is stated or estimated from
     the residuals [EQ-MEAS-CAL-060];
   - `matrix_gain_inverse_prediction`: the weighted least-squares inverse and
     its covariance by first-order propagation through `(G'WG)^-1 G'W`,
     including the uncertainty of `G`, `b` and the new reading, with the joint
     ellipsoidal region [EQ-MEAS-CAL-061], [EQ-MEAS-CAL-062];
   - `matrix_gain_coverage_study`: seeded coverage of the region and the
     sample covariance against the predicted one [EQ-MEAS-CAL-062];
   - the one-channel case equals `ols_line` and `inverse_prediction`
     [EQ-MEAS-CAL-063].
2. **A new module `measurement.calibration.calibration_functional_prior` (layer 5)**,
   standard library only:
   - `functional_calibration_posterior`: the line plus a Gaussian-process
     deviation with the squared-exponential covariance of known variance and
     length scale and known error standard deviations, the deviation
     integrated out, a flat or a Gaussian prior for the line; the mean,
     slope, variance and joint covariance of the curve [EQ-MEAS-CAL-064];
   - `FunctionalCalibrationPosterior.inverse_prediction`: the root of the
     mean curve and the first-order uncertainty
     `(var f + u_z^2) / m'^2` [EQ-MEAS-CAL-065];
   - `functional_prior_study`: data drawn from the prior to check the
     standardised curve error and the coverage of the curve and of the
     inverse prediction [EQ-MEAS-CAL-066].
3. **The new public names are exported from `uncertis.measurement`.** No
   existing module changes.
4. **The weights of the inversion** are the identity when there are as many
   channels as quantities (they drop out) and the inverse of the new
   reading's covariance otherwise; any positive-definite weights may be given.
5. **The deviation scales are inputs.** The variance and length scale of the
   deviation and the error standard deviations are not estimated; the
   posterior is conditional on them.

## Consequences

- The inverse prediction is first order. It is low when the relative
  uncertainty of the gain is not small, as for the scalar inversion, and for
  the curve it ignores the randomness of the slope at the root, which is zero
  at first order only.
- With an estimated error covariance the joint region uses `q F(q, n - q -
  1)`, a small-sample rule that was conservative in the simulated case
  (coverage 0.985 with MCSE 0.0038 at a nominal 0.95), not an exact interval.
- The Gaussian-process posterior forms and inverts the `n` by `n` matrix of
  the standards, so it is a dense method for tens to a few hundreds of
  standards; no sparse or low-rank variant is provided.
- The squared-exponential covariance of a long length scale makes the
  matrix badly conditioned. The tests use a length scale near the spacing of
  the standards, with a dense-conditioning agreement of 2.6e-11 relative, not
  machine precision.
- The mean curve must be monotone on the search interval; a non-monotone
  curve or an indication outside the curve raises an error rather than
  returning one of several roots.
- A nonlinear gain, a gain with errors in the reference vectors and a
  deviation prior for the multichannel model are not covered.

## Verification evidence

`tests/test_measurement_calibration_matrix_gain.py` (14 tests, about 11 s). No
roadmap fixture covers these packages, so no `FX-` identifier is used; each
oracle is named in the test module.

- One channel equals the scalar calibration (`ols_line`, `inverse_prediction`):
  slope and offset 1e-12, covariance 1e-12, inverse estimate and first-order
  uncertainty to 7.5e-14 relative (largest of all comparisons).
- Coefficients against a dense elimination of the normal equations and the
  covariance against the stacked linear map `T (Sigma kron I) T'`, three
  channels, two quantities, 12 standards: 4.4e-16 relative.
- Jacobian of the inversion against a dense central difference (step 1e-6),
  three channels, two quantities, a non-zero residual (largest component of
  the residual 0.45): largest relative gap 5.9e-9; the covariance equals
  `J C J' + M S M'` to 1e-12.
- Square gain: weights `[[3, 1], [1, 2]]` against the identity, estimate and
  covariance 2.2e-16.
- Joint region coverage, three channels and two quantities, 1000 replications:
  0.948 with MCSE 0.0070 for a stated error covariance (nominal 0.95), sample
  against predicted variance ratio within 0.052 of one; 0.985 with MCSE
  0.0038 for an estimated error covariance (conservative).
- Zero deviation variance against `ols_line` with the covariance scaled to the
  known error scale, and `inverse_prediction`: 2.5e-14 relative (largest).
- Dense Gaussian conditioning of the joint law of line, deviation and data
  (proper line prior, unequal error scales, eight standards, five evaluation points): mean, variance and
  cross-covariances within 2.6e-11 relative. The flat prior equals the
  generalised least-squares line (largest gap 2.7e-12) and the limit of a Gaussian
  prior of variance 1e10 (agreement required to 1e-6).
- Slope against a central difference of the mean: 7.6e-11 relative.
- Root of the mean curve: residual below 1e-12; first-order uncertainty equals
  the formula (1e-12).
- Standard deviation of the root over 2500 sampled posterior curves with the
  new indication perturbed by its uncertainty: within 3.4e-4 absolute of the
  first-order value (limit 0.017).
- Draws from the prior, 800 replications: standardised curve error mean
  -0.031 (limit 0.124) and variance 0.955 (limit 1 +- 0.14), curve coverage
  0.960 with MCSE 0.0069 and inverse-prediction coverage 0.946 with MCSE
  0.0080 at a nominal 0.95.
