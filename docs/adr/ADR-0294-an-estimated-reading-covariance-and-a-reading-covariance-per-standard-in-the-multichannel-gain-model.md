# ADR-0294: An estimated reading covariance and a reading covariance per standard in the multichannel gain model

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

The matrix-gain model `y = G x + b + e` of `measurement.calibration.calibration_matrix_gain`
takes the covariance of the reading errors as stated, or estimates it from the
residuals of one reading per standard. Two cases of the roadmap's calibration
package remained: a covariance estimated from replicate readings of each
standard, with the effect of the estimate on the inverse prediction, and a
different known reading covariance for each standard.

## Decision

1. **New module `measurement.calibration.calibration_gain_readings` (layer 5)**, standard
   library only, formulas derived here:
   - `replicate_gain_fit` and `ReplicateGainFit`: replicate readings with the
     covariance estimated by iterated generalised least squares (`"ml"`,
     `"unbiased"` or the pooled within-standard `"pooled"`) or held at a
     stated value, and `replicate_gain_log_likelihood` [EQ-MEAS-CAL-090];
   - `replicate_gain_inverse_prediction` and `ReplicateGainInverse`: the
     plug-in covariance, the first-order term of the estimated weights
     `(r' W r / nu) A^-1` for more channels than quantities, and the
     Hotelling radius `q nu / (nu - q + 1) F` for the joint region
     [EQ-MEAS-CAL-091];
   - `per_standard_gain_fit` and `PerStandardGainFit`: generalised least
     squares for a stated covariance at every standard, with the
     chi-square statistic [EQ-MEAS-CAL-092];
   - `replicate_gain_coverage_study` and `per_standard_coverage_study`
     [EQ-MEAS-CAL-093].
2. **The gain needs no correction for the estimated covariance.** Every
   channel has the same design, so the generalised least-squares gain does not
   depend on the covariance and the Hessian of the joint log-likelihood has no
   cross block; the covariance of the gain is `Se kron (X'MX)^-1` with the
   unbiased `Se`. The maximum-likelihood `Se` is low by `(N - q - 1) / N`.
3. **Both fits convert to `MatrixGainFit`** (`as_matrix_gain_fit`), so
   `matrix_gain_inverse_prediction` and the region of the common-covariance
   model apply unchanged.
4. **The Hotelling law is classical and was not read.** It is exact to first
   order for as many channels as quantities and is applied unchanged, and
   checked by simulation only, for more channels.

## Consequences

- The package imports `measurement.calibration.calibration_matrix_gain` and adds names to
  `measurement.__init__`; no existing function changes.
- The first-order term and the Hotelling radius are first-order results. With
  few degrees of freedom the corrected region still depends on the
  linearisation of the inverse.
- A covariance estimated separately for each standard, and a proof of the
  Hotelling region for more channels than quantities, remain open.

## Verification evidence

`tests/test_measurement_calibration_gain_readings.py` (no roadmap fixture,
every expected value from an independent route):

- Held covariance against `matrix_gain_fit` of the mean readings: gain 8.8e-16,
  covariance 1.5e-16, offsets 3.6e-15 (eight standards, three replicates);
  the estimated covariance held at its value: 0.0.
- Weighted normal equations in exact rational arithmetic for unequal counts:
  3.4e-15; mean outer product of the residuals reading by reading: 1.2e-15; the
  straight line through all readings for one channel: 0.0 and 2.9e-16.
- Damped Newton maximisation of the explicit per-reading likelihood from another
  start (seven parameters, finite-difference Hessian): coefficients 3.4e-13 to
  4.3e-12, covariance 1.0e-10, log-likelihood 6.1e-16.
- Joint Hessian by finite differences: cross block 3.7e-14 of the largest
  curvature, coefficient block against `Se_ML kron C^-1` 2.9e-11; the ratio of
  the maximum-likelihood to the unbiased covariance is 0.85 = 17/20 over 300
  seeded fits, which agree with the sample variance of the gain within 4.0%.
- Inverse prediction: plug-in covariance equal to `matrix_gain_inverse_prediction`
  at `Se / m0` (0.0), first-order term against the delta method through the
  Wishart covariance (1.3e-8) and the closed form (1.9e-16), zero for given
  weights, equal channels and quantities, and a stated covariance.
- Hotelling radius: the square of the Student-t quantile for one input
  (4.494, 5.9e-16), 8.418 against the chi-square 5.991 for two inputs with 13
  degrees of freedom, share below it 0.9462 with Monte Carlo standard error
  0.0028 over 6000 draws.
- Seeded coverage, 400 replications, 21 degrees of freedom: plug-in 0.905,
  `q F` rule 0.9325, corrected 0.945 (0.0114); `p = q = 2` with two new
  readings, 300 replications: 0.900, 0.9267, 0.9367.
- Per-standard fit: equal covariances reproduce `matrix_gain_fit` (gain 7.2e-16,
  covariance 5.8e-16, inverse prediction 1.7e-15), the 16 by 16 block-diagonal
  normal equations in exact arithmetic (gain 7.5e-16, covariance 2.0e-16,
  chi-square 8.549 with 10 degrees of freedom identical), scaling by a common
  factor (0.0); seeded coverage 0.955 (0.0104) against 0.995 (0.0035) for the
  common-covariance fit.
