# ADR-0257: Covariates and several failure modes for interval-censored records

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0232 added a Weibull time to out-of-tolerance from interval-censored
calibration records with one law for every instrument and one way of going
out of tolerance. Two items were left open: the scale of the law did not
depend on what is known about an instrument (operating temperature, load,
site), and an instrument that can fail in several ways, with the check
reporting which, had no model.

No source was read for this change. The interval-censored and the
competing-risks likelihoods are standard and are labelled as not re-read; the
scores through a linear predictor, the cause-specific interval likelihood
with its scores, the quadrature in log time and the cumulative incidence are
derived here and checked by independent routes in the tests.

## Decision

1. **A new module `measurement.traceability.oot_covariates_modes` (layer 5)**, standard
   library only, that imports `measurement.traceability.oot_interval_brownian`,
   `measurement.traceability.oot_survival` and `measurement.traceability.oot_noisy_replacement` without
   changing them:
   - `covariate_weibull_loglikelihood`, `fit_covariate_weibull`,
     `CovariateWeibullFit`: the accelerated-failure-time Weibull model with
     `log eta_i = mu + z_i' gamma` and a common shape, maximum likelihood by
     damped Newton iteration on analytic scores, with coefficients that can be
     held at given values, standard errors and a survival function for a
     covariate vector [EQ-MEAS-TRC-050];
   - `ModeRecord`, `competing_loglikelihood`, `fit_competing_weibull`,
     `CompetingWeibullFit`: independent latent Weibull times, one law per
     mode, from the cause-specific interval likelihood with the mode known or
     unknown for each record [EQ-MEAS-TRC-051];
   - `mode_cumulative_incidence` and `CompetingWeibullFit.cumulative_incidence`:
     the probability of going out of tolerance by a mode by a given time,
     summing with the other modes to one minus the survival
     [EQ-MEAS-TRC-052].
2. **The common fit is the special case.** With every coefficient held at
   zero `fit_covariate_weibull` is `fit_interval_weibull`; a mode that no
   record names has zero hazard (`eta = inf`, `beta = nan`) and with one mode
   left `fit_competing_weibull` is `fit_interval_weibull`.
3. **A near-singular information matrix gives no covariance.** A Cholesky
   pivot below `1e-10` of its diagonal element returns `covariance = None`,
   for example for a constant covariate with the intercept.
4. **The independence of the latent times of the modes is an assumption.** The
   records determine the cause-specific hazards only; the incidence of a mode
   is the probability in the presence of the other modes.
5. **The mode integral is Gauss-Legendre in log time**, 16 nodes on panels
   that start at `1 / max beta` and double up to `4 / beta_m`, down to the
   lower bound or, for a record that starts at zero, to
   `log R - 37 / beta_m`.

## Consequences

- The intercept is the log scale at zero covariates; with covariates far from
  zero it is an extrapolation correlated with the coefficients, so the
  covariates should be centred.
- A coefficient is a log time ratio, not a hazard ratio unless the shape is
  one; the shape does not depend on the covariates.
- The Wald intervals are asymptotic: in 100 seeded sets of 120 instruments the
  95 % intervals of the two coefficients cover in 0.91 and 0.94 of the sets.
- A mode with few events has a poorly determined shape; the fit does not
  regularize it and does not test the independence of the latent times.
- Time-varying covariates, a covariate effect on the shape, shared frailty, a
  cure fraction and dependent failure modes are not provided.

## Verification evidence

`tests/test_measurement_oot_covariates_modes.py` (no roadmap fixture; oracles
recomputed in the tests; 24 tests, about 23 s):

- Covariates: the log-likelihood equals the survival function written out
  record by record (relative difference 0 at three parameter sets), with
  zero coefficients it equals `interval_weibull_loglikelihood` to 3.6e-15,
  and the analytic scores equal central differences to 5.7e-10 relative. On
  200 seeded records the fit with both coefficients held at zero equals
  `fit_interval_weibull` (`eta = 1.76658`, `beta = 1.43665`, log-likelihood
  -375.481; differences 1.3e-16, 0 and 3.4e-13); holding `gamma = (0.35, -0.2)`
  equals `fit_interval_weibull` of the rescaled times (differences 1.3e-16, 0
  and 0); for 60 exact and 20 right-censored records with `gamma = 0.45` held
  the fit equals `fit_weibull_oot` of the rescaled times (differences 1.9e-16
  and 0, log-likelihood to 1.4e-14 after the Jacobian). On 150 seeded records
  the fit (`eta = 2.00074`, `beta = 1.78817`, `gamma = (0.25825, -0.43051)`,
  log-likelihood -254.802) is not exceeded by a Nelder-Mead maximization
  (difference 1.7e-10; coefficients within 8.5e-14 and 4.2e-8), the largest
  score is 2.4e-14 and the covariance equals the inverse of second differences
  (asserted 2e-4). Holding one coefficient at zero gives a likelihood-ratio
  statistic 8.581 against a Wald statistic 8.668. In 100 seeded sets of 120
  instruments the errors of `log eta`, `gamma_1` and `log beta` have means
  0.00038, 0.0143 and 0.0137 (Monte Carlo standard errors 0.0093, 0.0073 and
  0.0088; asserted within 4) and the Wald intervals cover in 0.91 and 0.94.
  A constant covariate gives `covariance = None`.
- Failure modes: for modes `(2, 1.8)` and `(3, 0.7)` the mode-known interval
  probabilities equal the tanh-sinh quadrature of `h_m S` in the original time
  (log differences 0 and 4.4e-16), add up to `S(L) - S(R)` to 3.3e-16, exact
  times equal the written-out densities and the scores of 12 records of every
  kind equal central differences to 1.2e-9. With a mode that no record names
  the likelihood equals `interval_weibull_loglikelihood` and the fit equals
  `fit_interval_weibull` (159 records: `eta = 1.61571`, `beta = 1.72983`,
  log-likelihood -290.476; differences 1.4e-16, 0 and 0). On 250 seeded
  instruments the fit (`eta = (1.96020, 3.20608)`, `beta = (1.72757, 0.87254)`,
  log-likelihood -588.531) is not exceeded by a Nelder-Mead maximization
  (difference 1.1e-13), the largest score is 9.2e-14 and the covariance equals
  the inverse of second differences. In 40 seeded sets of 200 instruments the
  errors of the four log parameters have means 0.0083, 0.0193, 0.0075 and
  -0.0049 (Monte Carlo standard errors 0.0078, 0.0208, 0.0105 and 0.0173).
- Incidence: equal to the tanh-sinh quadrature to 9.0e-15 relative on four
  parameter sets with two and three modes, adds up to `1 - S(t)` to 1.9e-14 up
  to `t = 40`, and equals the closed form for a common shape to 7.5e-16; in
  60000 seeded latent draws the empirical incidences at three times for both
  modes are within 1.79 Monte Carlo standard errors (asserted 4).
