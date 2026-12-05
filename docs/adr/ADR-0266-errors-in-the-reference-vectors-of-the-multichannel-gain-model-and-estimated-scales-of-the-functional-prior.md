# ADR-0266: Errors in the reference vectors of the multichannel gain model and estimated scales of the functional prior

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.calibration.calibration_matrix_gain` fits `y = G x + b + e` for a multichannel
instrument and inverts a new reading, but it takes the reference vectors of
the standards as exact. When the reference vectors are themselves measured,
the least-squares gain is attenuated and its covariance is too small: the
errors in the reference vectors were not part of the model. The functional
prior of `measurement.calibration.calibration_functional_prior` (a line plus a
squared-exponential Gaussian-process deviation) takes the variance and the
length scale of the deviation as inputs; they had no estimator, and the cost
of using an estimate instead of the true scales was not measured.

No source was read for this change. Every formula is derived here and checked
by independent routes in the tests. Two classical identities are used without
having been read and are labelled so in the registry: the Woodbury identity
(elimination of the true reference vectors, and the restricted likelihood as
the limit of a wide Gaussian line prior), each checked numerically.

## Decision

1. **A new module `measurement.calibration.calibration_gain_eiv` (layer 5)**, standard
   library only, using `uncertis.numerics.linalg` and
   `measurement.calibration.calibration_matrix_gain`. No existing module changes. The new
   public names are exported from `uncertis.measurement`:
   - `eiv_gain_fit` and `EivGainFit`: the joint maximum-likelihood estimate
     of `G`, `b` and the true reference vectors for measured vectors with
     known covariances `Sx_i` and a stated reading covariance `Se`; the true
     vectors are eliminated exactly, giving `(1/2) sum r' S^-1 r` with
     `S = Se + G Sx G'` [EQ-MEAS-CAL-070]; the solver alternates the exact
     update of the true vectors with a per-channel regression and finishes
     with Newton steps on the observed information [EQ-MEAS-CAL-071];
   - `eiv_gain_negative_log_likelihood`, `eiv_gain_gradient`,
     `eiv_gain_expected_information`, `eiv_gain_observed_information`: the
     objective, its closed-form gradient and the two information matrices at
     any coefficients [EQ-MEAS-CAL-071];
   - `eiv_gain_inverse_prediction`: the weighted inverse of
     `matrix_gain_inverse_prediction` with the covariance of the
     errors-in-variables coefficients [EQ-MEAS-CAL-072];
   - `eiv_gain_coverage_study` and `EivGainCoverageStudy`: seeded coverage of
     the joint region and the bias of the naive fit that ignores the errors
     [EQ-MEAS-CAL-073].
2. **A new module `measurement.calibration.calibration_functional_scales` (layer 5)**,
   standard library only, using `measurement.calibration.calibration_functional_prior`:
   - `functional_log_marginal_likelihood` and
     `functional_log_marginal_gradient`: the marginal likelihood of the
     indications with the deviation and the line integrated out (a Gaussian
     line prior, or the restricted likelihood for a flat one) and its
     gradient in the log scales [EQ-MEAS-CAL-074], [EQ-MEAS-CAL-075];
   - `estimate_functional_scales` and `FunctionalScaleFit`: a grid start and
     a projected BFGS search on a box, the observed information in the log
     scales, the bounds reached and the posterior at the estimate
     [EQ-MEAS-CAL-076];
   - `functional_inverse_with_estimated_scales` and `ScalePlugInInverse`: the
     inverse prediction at estimated or stated scales [EQ-MEAS-CAL-077];
   - `functional_scale_study` and `FunctionalScaleStudy`: coverage with the
     true and with the estimated scales for data drawn from the prior
     [EQ-MEAS-CAL-077].
3. **The two topics are two modules.** The work package asked for a new module
   and the two parts share no code; keeping them apart avoids a module that
   mixes a matrix-gain fit with a Gaussian-process likelihood.
4. **The reading covariance `Se` is stated and positive definite.** It is not
   estimated from residuals: with errors in the references the residuals do
   not identify it. The reference covariance may be zero, one common matrix or
   one matrix per standard, the same for one quantity as numbers.
5. **The covariance of the coefficients is the inverse of the expected
   information** evaluated at the adjusted true vectors; the observed
   information and its inverse are returned beside it.
6. **The determinant term is not in the functional likelihood.** The
   estimator maximises the joint likelihood over the true vectors, not an
   integrated one.

## Consequences

- The estimate is the functional maximum likelihood for known variances. Its
  covariance is first order and asymptotic in the number of standards; in the
  seeded study the mean predicted variances were 2 to 14 percent below the
  sample variances and the joint region covered 0.94 and 0.933 at a nominal
  0.95.
- The fit needs `n >= q + 2` standards and a gain of full column rank; the
  solver stops after 1500 alternating and 40 Newton iterations and reports
  `converged = False` instead of raising. A weak or unidentified design (few
  standards, spread of the references no larger than their errors) is not
  detected beforehand.
- The first-order inverse prediction ignores the nonlinearity of the inverse,
  as in the least-squares case, and the errors in the new reading are
  independent of those of the standards.
- The reading covariance must be common to all standards; per-standard
  reading covariances and correlated errors between the reference vectors of
  different standards are not covered. For one channel and one quantity with
  per-standard reference variances the result equals `york_line` only when the
  reading uncertainty is common.
- The deviation scales are weakly identified by a few standards. In the
  seeded study 52 of 250 estimates sat on a bound of the search box, the median
  of the estimated over the true variance was 0.63 (0.75, 1.03 and 0.93 in
  other runs) and the posterior mean curve with estimated scales covered the true
  curve less often than the one with the true scales. The inverse interval
  lost much less. The uncertainty of the scales is not propagated: no
  interval for the curve that accounts for it is provided.
- The search is a grid start with a quasi-Newton refinement and is not a
  global optimiser; the likelihood can be flat along a ridge, and the reported
  standard errors in the log scales are a local approximation.
- The cost is `O(n^3)` per likelihood evaluation, under 1 ms for ten
  standards on the development machine, and 100 to 140 evaluations per
  estimate with the default 9 by 9 grid.
- Nonlinear gains, correlated reference errors across standards, estimated
  reading covariance, the integrated likelihood with the determinant term, a
  Bayesian treatment of the scales and other kernels are not covered.

## Verification evidence

`tests/test_measurement_calibration_gain_scales.py` (21 tests, about 25 s).
The roadmap fixture `FX-05-DEMING` is used; no roadmap fixture covers the
remaining formulas, so no other `FX-` identifier is used and the oracles are
named in the test module.

- `FX-05-DEMING` through the one-channel errors-in-variables fit with equal
  variances (`Sx = Se = 1`): slope 0.97305483 against the stored 0.9730548324
  (difference 2.5e-11), intercept 0.1594268835 (4.9e-12); with `Sx = 0` the
  slope is 0.967332451 (3.1e-11) and with `Sx = 1e-10` within 1e-8.
- One channel against the existing scalar lines: the Deming slope for the
  ratio 0.25 / 0.09 (slope equal, intercept 5.8e-15 relative) and `york_line`
  with per-point reference uncertainties 0.2 to 0.4 and a common indication
  uncertainty 0.5 (slope 2.047753 equal, intercept 1.0e-15, covariance
  entries 8.3e-16).
- `Sx = 0` against `matrix_gain_fit` with the stated error covariance (three
  channels, two quantities, 12 standards): gain and offset 4.6e-16 relative,
  covariance 7.5e-16, inverse prediction 9.6e-16 and its covariance 1.8e-15.
- Dense joint objective in the coefficients and the true vectors (written in
  the test with its own elimination): the profile value equals the joint
  value at the fitted true vectors to 2.1e-16 relative; the Schur complement
  over the true vectors of a central-difference Hessian of the joint objective
  (22 variables, step 1e-3) equals `eiv_gain_observed_information` to 2.5e-10
  relative, while the observed and the expected information differ by 1.2e-2,
  so the check separates them; every entry of the joint gradient is below 1e-6
  in absolute value.
- At arbitrary coefficients (nine of them, 9 standards): the closed-form
  gradient equals central differences of the profile objective to 1.7e-9
  (scaled) and the closed-form Hessian equals their central-difference Hessian
  to 3.5e-7 relative.
- Expected information against the Schur complement of a dense Gauss-Newton
  matrix with explicit Jacobian (3 channels, 8 standards): 5.2e-16 relative;
  `covariance` equals its dense inverse to 4.9e-16.
- First-order covariance of the inverse prediction against a dense
  central-difference Jacobian sandwich with the coefficient covariance and
  the reading covariance: 1.2e-10 relative; one channel against
  `(u_z^2 + var b + 2 x cov(a, b) + x^2 var a) / a^2` to 1e-11.
- Seeded coverage (two channels, two quantities, 10 standards, reference
  variances 0.15 and 0.18, 100 replications, seed 21): joint region 0.94 with
  Monte Carlo standard error 0.024 against 0.62 (0.049) for the naive fit;
  biases of the estimate 0.023 and -0.018 against 0.094 and -0.138; predicted
  variances 0.0457 and 0.0645 against sample variances 0.0467 and 0.0714.
  Outside the test, three channels, 12 standards, 300 replications, seed 21:
  0.933 (0.014) against 0.743 (0.025).
- Marginal likelihood against a dense Gaussian density written in the test
  (10 standards): 2.6e-13 absolute for a Gaussian line prior; the flat-prior
  value equals the wide-prior value plus `log kappa` within 5.7e-7 at
  `kappa = 1e6` (limit 2e-5).
- Gradient in the log scales against central differences, both prior types
  at three pairs of scales: largest scaled gap 4.8e-7 (limit 1e-6); score
  identity over 400 prior draws: mean scores -0.036 and 0.114, standard
  deviations 0.79 and 2.12, standardised -0.92 and 1.07 (limit 4).
- Optimum against a 17 by 17 log grid on `tau^2` in `[1e-3, 10]` and `ell` in
  `[0.5, 20]`: estimates 0.1392 and 1.901 (flat prior, log likelihood -2.3221
  against -2.3362 at the best grid point) and 0.1442 and 1.923 (Gaussian prior,
  -3.2273 against -3.2387), both within one grid cell of the best point, no
  bound reached, gradients 2.3e-8 and 9.7e-10 at most, positive standard
  errors. A noisy exact line puts `tau^2` on its lower bound (1e-6).
- Stated scales give the known-scale inverse prediction exactly, and the
  estimated scales passed back as stated scales give the same estimate and
  uncertainty (identical floats).
- Seeded coverage loss (8 standards, `tau^2 = 0.09`, `ell = 2.5`, 250
  replications, seed 3, 5 by 5 start grid): curve interval 0.980 with the true
  scales (nominal standard error 0.014) and 0.920 with the estimated; 15 draws
  covered only with the true scales and 0 only with the estimated (sign
  statistic 3.9, limit 2.5); inverse interval 0.960 and 0.960; 52 estimates on
  a bound. Outside the test, 700 replications with a 4 by 4 grid: curve
  0.957 and 0.950 with the true scales against 0.880 and 0.891 with the
  estimated ones (seeds 3 and 4), inverse 0.956 and 0.944 against 0.947 and
  0.944.
