# ADR-0234: Noise parameters as inference variables and a stochastic aging rate

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

Work package 04 of the measurement roadmap covers instruments and observation
chains. ADR-0185 added noise parameters as inference variables of the chain
adapter and ADR-0204 the level-dependent noise, the influence response with a
linear aging of the gain and the coverage of the Laplace intervals. Two items
stayed open: estimating the parameters of a variance function of the level
from repeated readings at several levels, with an interval for its slope,
and an aging of the sensitivity that is itself random, with a filter that
gives the current sensitivity and its uncertainty.

No source was read for this change. Every formula is derived here and
checked by an independent route in the tests; the filtering references in
the references file are named as general references only.

## Decision

1. **A new module `measurement.signal.instrument_chain_inference` (layer 5)**,
   standard library only:
   - `level_statistics`, `variance_log_likelihood` and
     `fit_variance_function`: maximum likelihood of `v(x) = a + b x^2` with
     `a, b >= 0` from the group sums of squares, with the interior point by
     Fisher scoring and the two boundary maxima in closed form
     [EQ-MEAS-INST-020];
   - `wald_interval`, `profile_slope_interval` and `slope_interval_coverage`:
     the Wald and profile-likelihood intervals of the slope and a seeded
     coverage study [EQ-MEAS-INST-021];
   - `StateProcess`, `AgingModel` and `simulate_aging_record`: a state
     `(s, r)` of sensitivity and aging rate, each component a random walk or
     a mean-reverting process [EQ-MEAS-INST-022];
   - `aging_filter` and `predict_aging`: the Kalman filter in Joseph form,
     the log-likelihood of the innovations and the prediction to a later
     time [EQ-MEAS-INST-023].
2. **Boundary estimates are labelled.** A fit with `b = 0` or `a = 0` reports
   `boundary`, has no Wald interval for that parameter (the call is refused)
   and its profile interval is clipped at the parameter space.
3. **The deterministic limit is a test, not a mode.** With zero process
   variance the filter is the Bayesian regression on `(s_0, r)`; there is no
   separate code path.

## Consequences

- The readings are real numbers. The exact law of a quantized reading with
  level-dependent noise is in ADR-0204; a likelihood that combines it with the
  fit of `(a, b)` from codes is not provided.
- The variance function is `a + b x^2` only; a user function (as in
  `HeteroscedasticNoiseStage`) is not fitted. With a free mean per level the
  estimates carry the factor `(n_i - 1) / n_i` bias of maximum likelihood and
  the intervals do not correct for it.
- The profile cut-off is the asymptotic one; the seeded coverage study is a
  diagnostic at one design, not a guarantee.
- The aging transition couples `s` and `r` by an Euler step; it is not the
  exact discretization of an integrated Ornstein-Uhlenbeck process. Unknown
  process variances and noise standard deviation are not estimated (the
  log-likelihood of the innovations is returned for a user to maximize).
  Smoothing (a past sensitivity given later readings) is not provided.
- Pressure and loading as named inputs of the response remain open.

## Verification evidence

`tests/test_measurement_instrument_chain_inference.py` (no roadmap fixture;
oracles recomputed in the tests):

- Exact recovery: readings built as pairs `x +- sqrt(v)` give the generating
  `(0.4, 0.07)` with relative errors 1.1e-16 and 0, for known and free means.
- Likelihood: the reduced log-likelihood equals the sum of normal log densities
  of the raw readings at 1e-12; against a compass search on the raw-data
  likelihood (seeds 3, 8, 21) the maximum differs by at most 2.8e-14 and the
  parameters by at most 8.9e-8 (relative); no grid point beats the fit.
- Boundaries: falling mean squares give `b = 0` and `a` equal to the weighted
  mean; mean squares proportional to `x^2` give `a = 0` and `b = 0.3`, both at
  1e-12; the Wald interval of a boundary parameter is refused.
- Information against a finite-difference Hessian at exact moments: relative
  differences 7.9e-7, 1.8e-6 and 7.8e-7; Wald endpoints equal `b +- z sd`
  recomputed in the test at 1e-12.
- Profile interval: the deficit at both endpoints is -1.0e-13 and -7.6e-14
  against an independent golden-section profile; inside points stay below and
  outside points above the cut-off; profile and Wald agree to 3.2e-4 with 2000
  pairs per level; the lower limit is exactly 0 for a small slope.
- Coverage (seed 2026, 250 replications, level 0.9): Wald 0.884 and profile
  0.880 (MCSE 0.020 and 0.021), within 3 MCSE of nominal.
- Aging filter against the dense Gaussian conditioning for three models and
  1, 3 and 7 readings: largest absolute differences over means,
  covariances and log-likelihood 6.2e-15, 1.8e-15 and 2.8e-14, asserted at
  1e-10.
- Zero process variance equals closed-form Bayesian linear regression at
  1e-12; the prediction equals the filter through a blind reading at 1e-12;
  more process variance widens the prediction.
- Seeded simulation (1500 records, seed 77, three models): standardized
  errors of the final sensitivity have means -0.0051, -0.0163 and -0.0009
  (standard error 0.0258), variances 0.990, 0.997 and 0.989 (0.0365) and 90 %
  coverage 0.903, 0.906 and 0.895 (0.0077).
