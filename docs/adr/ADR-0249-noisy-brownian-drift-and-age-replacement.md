# ADR-0249: A Brownian drift read with noise and age replacement of an instrument

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0232 added a Brownian drift of the error of an instrument fitted from
calibration histories without reading noise, the probability of staying
inside two tolerance limits, and a fixed-interval cost model was added in
ADR-0220. Three items were left open: a reading with noise inflates the
fitted diffusion (increments of noisy readings are negatively correlated),
the stay probability did not use the uncertainty of the current error, and an
adjustment or replacement as an event with downtime and a failure-consequence
cost had no model.

No source was read for this change. The Kalman prediction-error
decomposition, the profile likelihood, the average of the stay probability
over the filtered state and the derivative of the cost rate are derived here
and checked by independent routes in the tests; the renewal-reward theorem is
classical and is labelled as not read and checked by simulation.

## Decision

1. **A new module `measurement.traceability.oot_noisy_replacement` (layer 5)**, standard
   library only, that imports `measurement.traceability.oot_interval_brownian` and
   `measurement.traceability.drift_nonlinear` without changing them:
   - `noisy_brownian_loglikelihood`, `noisy_brownian_filter`: the log-likelihood
     of the increments from the innovations of a Kalman filter started at the
     first reading with variance `r`, and the filtered state at the last
     reading of every history [EQ-MEAS-TRC-040];
   - `fit_noisy_brownian`: maximum likelihood of drift, variance rate and
     noise variance, with the drift by weighted least squares and the
     variance rate in closed form given the ratio `r / sigma^2`, and the ratio
     by a grid scan with golden-section refinement; a given noise variance
     (zero allowed) is the conditional fit [EQ-MEAS-TRC-041];
   - `filtered_stay_probability`: the two-barrier probability of
     `oot_interval_brownian` averaged over the Gaussian filtered state by
     composite Gauss-Legendre quadrature [EQ-MEAS-TRC-042];
   - `AgeReplacementCosts`, `age_replacement_cost_rate`,
     `simulate_age_replacement`: the long-run cost rate of replacement at an
     age or at failure with a replacement cost, a failure-consequence cost,
     downtimes and a downtime cost rate, and the simulation of its renewal
     process [EQ-MEAS-TRC-043];
   - `optimal_replacement_age`: the minimizing age by a grid and the root of
     the derivative, with run to failure reported when no finite age is
     better [EQ-MEAS-TRC-044].
2. **Boundary estimates are labelled.** A zero estimate of the noise variance
   is `boundary = "noise_zero"` and equals the noise-free fit; data without a
   random-walk component end at the search limit and are labelled
   `"search_limit"`.
3. **The parameters are treated as known in the stay probability.** The
   uncertainty of the fitted parameters is not propagated.
4. **The age-replacement policy is separate from the fixed-interval model of
   ADR-0220**, which assumes a failure found only at the next calibration.

## Consequences

- The ratio of the noise variance to the variance rate is weakly identified by
  a few increments: the estimate of the noise variance is zero in 1 of 120
  seeded sets of 48 increments (true `r = 0.04`), in 3 of 29 seeded sets of
  four histories of 23 increments (true `r = 0.03`; one more ended at the
  search limit) and in 11 of 29 seeded sets of three noise-free random-walk
  histories of 8 increments (two ended at the search limit); its profile
  likelihood is flat and no interval is provided for it.
- The filtered stay probability is conditional on the parameters and is too
  confident for short histories; it is a recommendation for a person to review.
- The optimal age is found on a grid of 800 values of `(T / eta)^beta`
  followed by a root of the derivative; a second local minimum between grid
  points is not excluded.
- Failures found only at a check (interval censoring), covariates, several
  failure modes and a cost of an adjustment that depends on the state of the
  instrument are not provided.

## Verification evidence

`tests/test_measurement_oot_noisy_replacement.py` (no roadmap fixture;
oracles recomputed in the tests; 27 tests, about 25 s):

- Likelihood: the innovations log-likelihood equals the dense Gaussian
  log-likelihood of the increments (Cholesky factor of the tridiagonal
  covariance) to 2.5e-16 relative in the worst of five parameter sets
  (asserted 1e-10); with `r = 0` it equals `brownian_loglikelihood` to 8.9e-15
  and the conditional fit equals `fit_brownian_drift` (differences 7e-18, 3e-17
  and 1.8e-15 in drift, variance rate and log-likelihood; standard errors
  identical).
- Fit: on four seeded histories the fit is `mu = 0.0635491`,
  `sigma^2 = 0.124789`, `r = 0.0217364` with log-likelihood -8.27782; two
  Nelder-Mead maximizations of the dense likelihood end 1.6e-14 below it with
  parameters within 4e-7 relative; scores by central differences 8.9e-11,
  -1.9e-9 and 1.7e-9; standard error of the drift equal to the curvature value
  to 6e-11 relative; with `r = 0.03` fixed the fit equals a Nelder-Mead maximum
  to 1.1e-14. Seeded study (120 sets, truth `mu = 0.1`, `sigma^2 = 0.09`,
  `r = 0.04`): mean drift error 0.0016 (standard error 0.0057), mean `sigma^2`
  0.0795 (0.0042), mean `r` 0.0401 (0.0016), against the noise-free fit with a
  mean `sigma^2` of 0.239 (0.0047). Random-walk data give `r = 0` labelled
  `noise_zero` with the noise-free variance rate to 1e-14; a straight line with
  alternating noise ends at the search limit.
- Filter: the filtered mean and variance equal the dense Gaussian posterior
  under a prior variance of 1e7 on the first error to 1e-5 relative (asserted);
  with `r = 0` the state is the last reading with variance zero.
- Averaged stay probability: equal to `brownian_stay_probability` for zero
  variance; 16 against 40 Gauss-Legendre nodes differ by at most 1.4e-17 and a
  4000-panel Simpson rule by at most 1.4e-14 on three cases; the half-normal
  integral for zero drift and a lower limit at -40 agrees to 4.0e-14 on three
  cases; a seeded bridge simulation (12000 paths per horizon) is within 0.88
  and 0.86 standard errors; over 300 seeded histories the mean predicted
  probability from the true parameters and the filtered state is 0.5547 against
  a frequency 0.5933 (1.88 standard errors).
- Age replacement: the closed form equals the quadrature definition to
  4.7e-13 relative on four parameter sets at five ages; the exponential closed
  form to 1e-12; optimal ages 1.28301, 2.33596, 0.325835 and 2.48466 with cost
  rates 1.89288, 1.32348, 1.70168 and 1.80611 are not beaten by a 500-point
  grid (1e-8), agree with a local grid to 1e-3 relative, have slopes below
  1e-7 and satisfy the classical condition to 1e-8; scaling laws hold to 1e-9;
  renewal simulations of 150000 cycles are within 1.6 standard errors of the
  formula in all eight cases tested; a non-increasing hazard and a case without
  failure cost give run to failure.
