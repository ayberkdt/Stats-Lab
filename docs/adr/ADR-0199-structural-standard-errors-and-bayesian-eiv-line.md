# ADR-0199: Standard errors of the structural line and a Bayesian errors-in-variables line

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

`measurement.calibration.calibration_bayes.structural_line_fit` (ADR-0175) returns the
maximum-likelihood structural errors-in-variables line, for a known variance
ratio or known error variances, without any statement of its uncertainty. Work
package 05 of the measurement roadmap also names a Bayesian
errors-in-variables posterior with latent reference values and a coverage
study of its credible interval. The roadmap gives no formulas for either, so
both are derived here and each is checked by a second, independent route.

## Decision

1. **New module `measurement.calibration.calibration_structural` (layer 5)**, standard
   library only, importing the fit and the validation helpers of
   `calibration_bayes`:
   - `structural_standard_errors` and `StructuralStandardErrors`: the
     asymptotic covariance of `(a, b, mu, s, vx, vz)` by the delta method on
     the five sample moments, with the Wishart moment covariance, a
     central-difference Jacobian taken at the moments the fitted law implies,
     standard errors and Wald intervals [EQ-MEAS-CAL-030];
   - `structural_bootstrap` and `StructuralBootstrap`: a pairs bootstrap with
     boundary resamples counted and excluded, never replaced, giving standard
     errors, bias, normal and percentile intervals [EQ-MEAS-CAL-031];
   - `structural_se_study`, `StructuralSeStudy` and `IntervalMethodRow`: a
     seeded simulation of the coverage of the delta, bootstrap-normal and
     bootstrap-percentile intervals, each with its binomial Monte Carlo
     standard error, and of the ratio of the mean standard error to the
     standard deviation of the estimates [EQ-MEAS-CAL-031];
   - `EivPrior`, `EivState`, `ConditionalLaw`, `eiv_log_joint` and
     `eiv_full_conditional`: the structural model with latent reference
     values, known standard uncertainties (scalar or per point) and a declared
     proper prior (normal slope, intercept and mean, inverse-gamma variance),
     with every full conditional exposed [EQ-MEAS-CAL-032];
   - `bayesian_eiv_line`, `BayesianEivPosterior`, `PosteriorSummary` and
     `effective_sample_size`: a seeded Gibbs sampler, with the effective sample
     size and the Monte Carlo standard error of each summary
     [EQ-MEAS-CAL-033];
   - `bayesian_eiv_coverage_study` and `EivCoverageStudy`: the simulated
     coverage of the credible interval of the slope with its binomial
     standard error and the prior it used [EQ-MEAS-CAL-033].
2. **The Jacobian is taken at the implied moments.** For a known ratio they
   equal the sample moments and the result is the inverse Fisher information;
   for known variances (five moments, four parameters) it makes the result the
   inverse expected information. At the sample moments the two would differ
   by terms of order `n^(-1/2)`.
3. **The prior is declared and stored.** No flat improper prior is placed on
   the latent values; `EivPrior.describe` states the prior in reports. A
   credible interval is not reported as a confidence interval: the coverage
   study is a frequentist check at a fixed truth and is read with its prior.
4. **Failures are counted.** Bootstrap resamples and simulated data sets whose
   fit is a boundary solution are excluded and counted in `failed` and
   `failed_fits`.
5. No existing numerical behaviour changes; two sentences in
   `calibration_bayes` and in EQ-MEAS-CAL-024 that said the standard errors and
   the Bayesian posterior were missing now point to the new module.

## Consequences

- Not started in work package 05: dark uncertainty with uncertain reference
  values, a reference law for the boundary likelihood-ratio statistic, the
  exact Lieberman-Miller-Hamilton interval, nonlinear and matrix-gain
  multichannel terms, and the source-graph adapter. The Bayesian model is the
  structural one with known error variances; unknown error variances, a
  functional (fixed-`xi`) prior and non-normal latent laws are not covered.
- The delta covariance is asymptotic. At `n = 20` with a known ratio the Wald
  interval undercovers (below), so the bootstrap or the Bayesian interval is
  the better report at small `n`; the library reports both and does not pick.
- The Gibbs chain has no multi-chain convergence diagnostic; the effective
  sample size is the only mixing statement made, and the study reports its
  mean.
- The pure-Python sampler costs about 0.15 to 0.3 s per data set of 20 points
  and 500 to 1000 sweeps; the coverage study is a research tool, not a
  routine call.

## Verification evidence

`tests/test_measurement_calibration_structural.py` (24 tests), with the
fixture ID in the test names. FX-05-DEMING data (8 pairs, stored slope
0.9730548324, intercept 0.1594268835):

- Point estimates equal the stored values to half a unit of the last digit;
  the known-ratio estimates of `vx`, `vz` and `s` equal `structural_line_fit`
  at 1e-12.
- Delta covariance against the inverse Fisher information written out from the
  analytic derivatives of the bivariate normal law: the largest difference of
  the scaled entries (covariance over the product of the standard errors) is
  6.0e-9 for the known ratio of one (5 by 5) and 6.1e-10 for known standard
  uncertainties 0.3 and 0.3 (4 by 4); the test tolerance is 2e-6 (central
  differences). Stated parameters have zero rows. Standard errors for the
  ratio-one fit: slope 0.0379996, intercept 0.192354, `mu` 0.805790, `s`
  2.59719; for `u = 0.3`: slope 0.065613, intercept 0.331739; slope Wald
  interval (0.844456, 1.10165).
- Pairs bootstrap, 200 resamples, seed 4: reproducible, no failures,
  bootstrap standard error of the slope 0.0437 against 0.0380 (delta); at
  `n = 300` the ratio bootstrap to delta lies within 0.15 of one.
- Simulated comparison (slope 1.5, intercept 0.5, `mu` 2, `s` 4, `u = 0.5`,
  known variances), 600 data sets at `n = 300`, seed 11: coverage 0.935
  (MCSE 0.0101, z -1.69), mean standard error over the standard deviation of
  the estimates 0.954. A larger run reported here and not asserted (3000
  data sets, seed 101): `n = 300` 0.9477 (MCSE 0.0041, z -0.59, ratio 0.985);
  `n = 50` 0.9577 (z 1.93); `n = 20` 0.9563 (z 1.59). Known ratio, 3000
  data sets, seed 102: `n = 50` 0.9427 (z -1.84, ratio 0.987); `n = 20`
  0.9350 (MCSE 0.0045, z -3.77, ratio 0.927), so the delta interval
  undercovers at `n = 20` and its standard error is 7 percent too small.
  Bootstrap at `n = 20`, known ratio, 1500 data sets with the bootstrap on
  the first 300 (199 resamples, seed 103): delta 0.940 on those 300 (ratio
  0.903), bootstrap-normal 0.950 (MCSE 0.0126, ratio 1.000),
  bootstrap-percentile 0.940.
- Gibbs conditionals against brute-force normalisation of `eiv_log_joint` on a
  grid, for `xi_3` (4001 points), `mu` (4001 points), `1 / s` as a gamma with
  the Jacobian (6001 points) and `(a, b)` on a 161 by 161 grid. Measured
  relative differences of mean and variance: `xi_3` 0 and 1.1e-15, `mu`
  2.0e-16 and 5.4e-16, `1 / s` 1.7e-7 and 3.9e-6 (truncation of the grid at
  `1e-4`); the test tolerances are 1e-9, 1e-8, 1e-6 and 1e-5, and 1e-8 to 1e-6
  for the bivariate case. Log density differences of the joint and of the
  conditional agree within 1e-10.
- Sampler on the FX-05-DEMING data with `u = 0.3` (prior slope and intercept
  sd 10, `mu` sd 10, inverse-gamma(1, 1) variance; 5000 sweeps after 500,
  seed 3): posterior slope mean 0.984946, sd 0.0671975, 95 percent interval
  (0.860498, 1.12159), effective sample size 1655.5; the ML slope is 0.973055
  with delta standard error 0.0656, so the posterior mean is within one
  standard error of it and the standard deviations agree within 25 percent
  (ratio 1.02).
- Sampler as a whole: truth drawn from the prior (slope `N(0, 2^2)`,
  intercept `N(0, 2^2)`, `mu` `N(0, 3^2)`, `s` inverse-gamma(3, 6), 10 points,
  `u = 0.5`, 400 sweeps after 100), 50 data sets: 47 covered (0.94), within
  the 3.5 binomial standard errors of 0.95 that the test allows.
- Coverage study of the credible interval at a fixed truth (slope 1.5,
  intercept 0.5, `mu` 2, `s` 4, `u = 0.5`, the prior above): test run, 30 data
  sets of 20 points, 300 sweeps after 100, seed 5: 28 covered, share 0.9333,
  MCSE 0.0455, mean length 0.419, mean effective sample size 52. Larger runs
  reported here and not asserted (800 sweeps after 200): `n = 20`, 400 data
  sets, seed 201: 0.9425 (MCSE 0.0116, z -0.69, mean length 0.445, mean ESS
  133); `n = 50`, 300 data sets, seed 202: 0.9367 (MCSE 0.0141, z -1.06, mean
  length 0.260, mean ESS 136).
- Effective sample size: independent draws give more than 0.6 N; AR(1) with
  `phi = 0.8` matches `N (1 - phi) / (1 + phi)` within 25 percent; a constant
  chain gives 1.

References: [EQ-MEAS-CAL-030], [EQ-MEAS-CAL-031], [EQ-MEAS-CAL-032],
[EQ-MEAS-CAL-033], [EQ-MEAS-CAL-024], [REF-FULLER-1987],
[REF-CARROLL-ET-AL-2006], [REF-EFRON-TIBSHIRANI-1993],
[REF-GELMAN-ETAL-2013].
