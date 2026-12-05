# ADR-0175: Structural line, calibration estimators, Bayesian inverse prediction and dark uncertainty

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 05 of the measurement roadmap already has the OLS, Deming and
York lines, inverse prediction, orthogonal distance regression, multichannel
calibration and the chain adapter (ADR-0164). The progress ledger lists four
items as not started: the structural errors-in-variables line, the
comparison of the classical and the inverse estimator together with a Bayesian
estimator, dark uncertainty in calibration, and a calibration coverage study.
The roadmap defines each of them by its model or property, not by a formula;
the exact Lieberman-Miller-Hamilton interval stays out of scope for that
reason.

## Decision

1. **New module `measurement.calibration.calibration_bayes` (layer 5)**, standard
   library only, reusing `ols_line`, `deming_slope` and
   `calibration_inverse_interval`:
   - `structural_line_fit`: maximum likelihood for normal true reference
     values with a known variance ratio (all five moment equations solved
     exactly) or known error variances (largest eigenvalue of
     `D^(-1/2) T D^(-1/2)`), returning the functional Deming slope for
     comparison [EQ-MEAS-CAL-024];
   - `compare_inverse_estimators` and `estimator_error_study`: the classical
     estimate by default, the inverse (Krutchkoff-type) estimate as a
     labelled alternative, and a seeded paired simulation of bias and mean
     squared error with Monte Carlo standard errors [EQ-MEAS-CAL-025];
   - `bayesian_inverse_prediction` with a declared proper prior
     (`InversePrior.uniform` or `.normal`): the posterior of `x0` on a grid
     with mean, sd, median, mode and an equal-tailed interval
     [EQ-MEAS-CAL-026];
   - `dark_uncertainty_fit` (ML or REML profile likelihood in `tau^2`, with
     the stated-only fit and covariance kept beside it),
     `dark_uncertainty_posterior` and `dark_uncertainty_prior_sensitivity`
     [EQ-MEAS-CAL-027], [EQ-MEAS-CAL-028];
   - `calibration_coverage_study`: seeded simulation of the coverage of the
     single-use or multiple-use interval with its binomial Monte Carlo
     standard error [EQ-MEAS-CAL-029].
2. **The relation of the structural to the functional fit is a result, not a
   claim.** The slopes are identical (the Deming slope); the structural error
   variance is exactly twice the functional ML one, and the OLS slope is the
   structural slope times the reliability ratio. All three are tested as
   identities.
3. **Priors are declared inputs.** The posterior of `x0` needs a proper prior
   on `x0` (a flat improper prior gives a non-normalisable tail) and is stored
   with its text description; the prior of the dark standard deviation is
   uniform on a declared `[0, tau_max]` with a sensitivity function and the
   density at the bound returned. The flat prior on `(a, b)` and `1 / s` is a
   stated choice and is not drawn from the roadmap.
4. **Unsupported inputs raise `ValueError`** (a missing or doubled variance
   specification, an infinite ratio, error variances that explain all the
   spread, a zero cross-product, a uniform prior with a grid range, data on an
   exact line, a criterion without a maximum), never a silent default.

## Consequences

- Not started: standard errors of the structural estimates, the Bayesian
  errors-in-variables posterior with latent reference values (the roadmap
  asks for the existing NUTS, TMCMC or pCN and gives no formula), dark
  uncertainty with uncertain references, a reference distribution for the
  boundary likelihood-ratio statistic, the exact Lieberman-Miller-Hamilton
  interval, and a Bayesian credible-interval coverage study.
- The posterior of `x0` treats the mean of the new readings as one observation
  of variance `s^2 / m`; individual replicate scatter is not modelled
  separately.
- The grid posteriors are accurate to the trapezoid rule on the stated grid;
  `edge_density_ratio` shows when a grid or a declared bound cuts the mass.
- ML dark-uncertainty estimates are biased low in small samples; REML is the
  recommended criterion and both are offered.

## Verification evidence

`tests/test_measurement_calibration_bayes.py`, fixture IDs in the test names:

- FX-05-DEMING: structural slope 0.9730548323746 against the stored
  0.9730548324, intercept 0.1594268835049 against 0.1594268835, OLS slope
  0.9673324509686 against 0.967332451; the moment equations at relative
  1e-12; functional variance `R / (2 n)` and structural `R / n` at 1e-12;
  `slope * reliability = OLS slope`; axis swap with the reciprocal ratio
  gives the reciprocal slope; known variances `(0.3, 0.6)` give the Deming
  slope for ratio 4; the likelihood is lower at every perturbation of the
  maximum. The classical estimate matches `inverse_prediction`, the inverse
  estimate matches the regression of `x` on `z`, and the shrinkage identity
  holds at 1e-12. The grid posterior density ratios agree with a
  two-dimensional quadrature of the residual sum of squares over `(a, b)` to
  3e-14 (2.9e-14 at `x0 = 2`, 1e-15 at 4, 1e-14 at 5.5).
- FX-05-GUM-H3: residual standard deviation 0.0034976 against the stored
  0.003498; with `u = 0.002` the ML dark variance 6.008780e-06 equals
  `RSS / n - u^2` and the REML one 8.232954e-06 equals
  `RSS / (n - 2) - u^2` (relative 1e-9); with `u = 0.01` the estimate is zero
  and nothing is inflated; graded `u` estimates maximise an independently
  recomputed criterion; the posterior of `tau` has unit area, its mode is the
  REML estimate to the grid step and its mean matches an independent sum.
- FX-05-STRD-NORRIS: with the certified slope 1.00211681802045, intercept
  -0.262323073774029 and residual sd 0.884796396144373 declared as true, 1500
  seeded replications give a coverage of 0.954667 (1432 of 1500), Monte Carlo
  standard error 0.005371, z against 0.95 of 0.83; a diffuse posterior
  reproduces the classical estimate (relative difference 4e-14) and its sd is
  1.030777 times the first-order uncertainty against `sqrt(34 / 32)` = 1.030776.
- FX-05-FIELLER (property): near-zero slope gives unbounded single-use sets
  (94 % of 1000 replications) whose coverage 0.953 stays within the binomial
  error of 0.95.
- Seeded simulations as independent checks only: OLS attenuated to
  `a s / (s + vx)` while the structural slope is not; REML dark variance
  centred on the truth where ML falls below it; the inverse estimator biased
  towards the mean at the ends (bias 0.79 and -0.80 against -0.25 and 0.23, 3000
  replications, seed 11) with lower mean squared error at the centre (1.54
  against 3.04, Monte Carlo standard errors 0.044 and 0.095; at the ends it is
  also lower here, 2.50 against 4.49, because the noise is large); a 95 %
  credible interval with frequentist coverage near 95 %.
