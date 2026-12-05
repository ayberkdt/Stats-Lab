# ADR-0298: A covariate effect on the Weibull shape and replacement at an age by covariate profile

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0257 added the accelerated-failure-time Weibull fit for interval-censored
times to out-of-tolerance, in which covariates change the scale and the shape
is common to all instruments. ADR-0249 added the cost rate and the optimal age
of age replacement for one Weibull law. Two items were left open: a covariate
that changes the spread of the times (the shape) and not only their level, and
a replacement age for instruments whose covariates are known, which differ
between instruments and so have different laws.

No source was read for this change. The interval-censored likelihood and the
renewal-reward cost rate are standard and are labelled as not read; the
likelihood with a shape per record, its exact scores, the observed information,
the held-coefficient fit, the plug-in policy per profile and the first-order
uncertainty of the optimal age are derived here and checked by independent
routes in the tests.

## Decision

1. **A new module `measurement.traceability.oot_shape_replacement` (layer 5)**, standard
   library only, that imports `measurement.traceability.oot_covariates_modes`,
   `measurement.traceability.oot_interval_brownian` and `measurement.traceability.oot_noisy_replacement`
   without changing them:
   - `shape_covariate_weibull_loglikelihood`,
     `shape_covariate_weibull_scores`, `fit_shape_covariate_weibull`,
     `ShapeCovariateWeibullFit`: the Weibull model with
     `log eta_i = mu + z_i' gamma` and `log beta_i = rho + w_i' delta` for
     interval, exact and right-censored records, its exact scores, damped
     Newton fit with coefficients of either set held at given values
     [EQ-MEAS-TRC-080];
   - `shape_covariate_weibull_information` and the covariance of the fit, the
     observed information assembled from the second derivatives of each record
     in `(mu_i, rho_i)` [EQ-MEAS-TRC-081];
   - `covariate_replacement_age`, `covariate_replacement_ages`,
     `CovariateReplacementAge`: the optimal age and cost rate of
     `optimal_replacement_age` for the scale and shape of a profile
     [EQ-MEAS-TRC-082], with first-order standard errors of the optimal age and
     of the cost rate from the parameter covariance [EQ-MEAS-TRC-083].
2. **The existing models are the special cases.** With the shape coefficients
   held at zero the fit equals `fit_covariate_weibull` and its
   log-likelihood equals `covariate_weibull_loglikelihood`; with no covariate
   on either side it equals `fit_interval_weibull`. The age of a profile is
   that of `optimal_replacement_age` for the same scale and shape, and the age
   of a fit without covariates is that of the common fit.
3. **Either covariate matrix can be absent.** A matrix may be `None` (no
   column); the parameter vector is `(log eta, gamma, log beta, delta)` and the
   covariance is given in that order with zero rows and columns for held
   coefficients.
4. **The record information is exact up to a difference of exact scores.** The
   `2 x 2` matrix of second derivatives of a record in `(mu_i, rho_i)` is the
   central difference of the exact record scores, and the Hessian of the
   log-likelihood is its sum over records carried by the designs of the
   records. A candidate whose log shape exceeds 40 in absolute value, or whose
   record term overflows, has log-likelihood `-inf`.
5. **The uncertainty of the policy is first order.** The gradients of the
   optimal age and of the cost rate with respect to `(mu_i, rho_i)` are central
   differences of the optimal policy; they equal the implicit-function gradient
   of the stationarity condition and the partial derivative of the cost rate at
   the optimum. The standard error of the age is `None` when the age is
   infinite or the optimal policy changes kind within the steps, and zero for an
   age capped by the policy.

## Consequences

- The shape coefficients are determined by the spread of the times and need
  records on both sides of the crossing; with few failures their standard
  errors are large, and a constant shape covariate is collinear with the
  intercept (no covariance).
- A profile with a shape of at most one and no failure-consequence cost is run
  to failure, so a shape covariate can move a profile between a finite age and
  none within the uncertainty of the fit; the standard error of the age then
  does not exist and is reported as such.
- The standard error of the optimal age is the delta method on the parameter
  covariance. It ignores the uncertainty of the costs and downtimes, the
  covariate values of the profile and a second local minimum of the cost rate,
  and it is not a confidence interval for a flat minimum.
- The replacement policy takes one set of costs and downtimes for all
  profiles. Costs that depend on the profile, an age that is chosen for a group
  of profiles jointly, a replacement whose cost depends on the covariates and
  covariates that change at unknown times are not provided.
- The fit costs about 0.2 s for 150 records with six parameters in pure Python.

## Verification evidence

`tests/test_measurement_oot_shape_replacement.py` (no roadmap fixture; oracles
recomputed in the tests; 22 tests, about 17 s after the package import):

- Likelihood: the log-likelihood of 11 records of every kind equals the survival
  function written out record by record with a scale and a shape per record
  (largest relative difference 9.6e-16 at three parameter sets); with the shape
  coefficients zero it equals `covariate_weibull_loglikelihood` (difference 0)
  and with no covariate `interval_weibull_loglikelihood` (below 1e-13). The
  exact scores equal central differences to 1.1e-9 relative. The information
  equals four-point second differences (step 1e-3) to 9.6e-5 absolute and is
  symmetric.
- Fit: on 200 seeded records the fit with the shape coefficients held at zero
  equals `fit_covariate_weibull` (`eta = 1.83007`, `beta = 1.94426`,
  log-likelihood -341.285, differences 0) and the fit with no covariate equals
  `fit_interval_weibull` (`eta = 1.65769`, `beta = 1.42401`,
  log-likelihood -371.525, differences 0 and 4.6e-16). On 150 seeded records the
  fit (`eta = 2.15746`, `beta = 1.67294`, scale coefficients 0.285669 and
  -0.475793, shape coefficients 0.583048 and -0.168124, log-likelihood -235.398)
  is not exceeded by a Nelder-Mead maximization (difference 2.3e-13, parameters
  within 4.3e-8), its largest score is 5.2e-14 and its covariance equals the
  inverse of second differences to 5.1e-6. On 250 records the likelihood-ratio
  statistics of a held true-zero and a held true-0.5 shape coefficient are 0.802
  and 14.716. In 16 seeded sets of 150 instruments the errors of the six
  parameters have means 0.0054, -0.0080, -0.0044, 0.0226, 0.0047 and 0.0317
  (standard errors 0.017, 0.012, 0.018, 0.026, 0.038 and 0.020) and the Wald
  intervals cover in 15, 16, 16, 15, 15 and 15 sets.
- Policy: for three profiles (costs 1, 5, 0.1, 0.2 and 2) the ages 0.909840,
  0.857178 and 0.668861 and cost rates 2.59432, 1.88470 and 3.62991 equal
  `optimal_replacement_age` for the profile scale and shape, are not above an
  exhaustive scan (age differences 3.5e-8, -4.0e-9 and -9.1e-9, rate differences
  at most 4.4e-16), and two seeded renewal simulations of 80000 cycles are 0.35
  and 0.55 standard errors away. A fit without covariates gives the age 0.818535
  and rate 2.85700 of the common fit (differences 6.7e-16 and 8.9e-16).
- Uncertainty: the standard errors of the age (0.057721, 0.056255 and 0.089325)
  and of the cost rate (0.23161, 0.19163 and 0.37660) equal the implicit-function
  and envelope route (relative differences at most 6.1e-8) and, without
  covariates, the route with the covariance of the common fit (0.0478354 against
  0.0478354). In 24 seeded refits the spread of the optimal age is 0.044249
  against a standard error 0.050106 (ratio 1.13, all 24 within 1.96 standard
  errors of the true age) and in 100 further refits 0.045149 against 0.044306
  (ratio 0.98).
