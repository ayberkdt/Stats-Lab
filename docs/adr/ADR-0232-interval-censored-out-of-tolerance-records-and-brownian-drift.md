# ADR-0232: Interval-censored out-of-tolerance records and a Brownian drift of the error

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0220 fitted a Weibull law to the time to out-of-tolerance from records that
are either exact event times or right-censored, and noted that an
out-of-tolerance state is only discovered at a check, so an event time is the
as-found check time and a right bound of the true crossing time. Interval
censoring between checks was left unimplemented, and so was a model in which
the error of an instrument is a continuous random process, which is the other
common way to plan a recalibration interval from histories of readings.

No new source was read for this change. The right-censored likelihood of
`[REF-KLEIN-MOESCHBERGER-2003]` and the method families of
`[REF-ILAC-G24-2022]` are named but not re-read; the two-barrier first-passage
law of a Brownian motion with drift is a classical result that was not read
here. Every formula is derived here and checked by an independent route in the
tests.

## Decision

1. **A new module `measurement.traceability.oot_interval_brownian` (layer 5)**, standard
   library only, importing `measurement.traceability.oot_survival` and
   `measurement.traceability.drift_nonlinear` without changing them:
   - `IntervalOotRecord`, `interval_record_from_checks`: a record is the
     interval `(L, R]` that contains the crossing time (`R = inf` for a record
     that was still in tolerance, `L = R` for an exact time);
   - `fit_interval_weibull` and `interval_weibull_loglikelihood`: the Weibull
     likelihood with `S(L) - S(R)`, `f(t)` and `S(L)` terms, the scores written
     in `expm1` forms that stay accurate for short intervals, a damped Newton
     iteration in `(log eta, log beta)` started from the fit that takes the
     middle of every interval as the time, a covariance from central
     differences of the scores, and `IntervalWeibullFit.to_oot_fit()` to hand
     the law to `weibull_interval` [EQ-MEAS-TRC-030];
   - `fit_brownian_drift` and `brownian_loglikelihood`: drift and diffusion by
     maximum likelihood from the increments of calibration histories (the
     drift is the total change over the total time, the variance rate the
     mean squared standardized residual, divisor `N`) [EQ-MEAS-TRC-031];
   - `brownian_stay_probability`: the probability that the error has stayed
     inside two limits at every time up to `t`, by an image series (for
     `sigma^2 t / w^2 < 0.1`, each term in log space) and an eigenfunction
     series (otherwise), both derived here with a change of measure
     [EQ-MEAS-TRC-032];
   - `brownian_interval`: the root of `S(T) = target` by bracketing and Brent's
     method, with an optional lower confidence limit from the delta method and
     a policy maximum [EQ-MEAS-TRC-033].
2. **Derived here.** The interval-censored scores, the Brownian maximum-likelihood
   estimates and the two series are derived in this change; the Brownian
   first-passage law is labelled as a classical result that was not read.
3. **Limits are stated.** The Brownian model reads the error without noise,
   conditions on the first reading of each history and assumes a constant drift
   and diffusion; noisy readings would add a negative correlation between
   increments that is not modelled. The confidence limits are asymptotic.

## Consequences

- Not started: a Brownian drift with noisy readings (a state-space or
  Kalman-filter likelihood), time-varying or instrument-specific drift and
  diffusion, a drift-dependent diffusion, interval censoring with covariates or
  several failure modes, a Bayesian fit, a cost model for the Brownian law and
  the join of the two models.
- The fit of the interval-censored Weibull law needs at least one record with a
  finite upper bound; with only left-censored records the shape is weakly
  identified and the covariance may be missing.
- The stay probability was tested for a drift of about 56 diffusion units per
  band width (`mu w / sigma^2`); the terms are evaluated in log space and the
  value is clipped to the unit interval, but larger ratios were not examined.
- The simulated bias and coverage figures hold at the stated sizes and seeds.
  The Wald limits cover slightly above 95 % for the Weibull fit and the delta
  lower limit of the Brownian interval slightly below (0.930), which is the
  usual asymptotic behaviour at this size.

## Verification evidence

`tests/test_measurement_oot_brownian.py` (28 tests). The roadmap has no
fixture for these models, so no test carries an `FX-` identifier; the oracles
are recomputations by an independent route:

- Interval-censored Weibull: the analytic scores equal central differences of
  the public log-likelihood to 1.5e-9 relative at three parameter pairs on 11
  records of every kind; with exact and right-censored records the fit equals
  `fit_weibull_oot` (`eta = 2.09261`, `beta = 1.41944`, differences 4.4e-16 and
  2.2e-16, log-likelihood -81.4034 with difference 0, covariance to 5.4e-11);
  intervals `(t (1 - eps), t]` give relative differences of `eta` of 3.28e-3,
  3.28e-5 and 3.28e-7 at `eps` = 1e-2, 1e-4, 1e-6 (proportional to `eps`); the
  covariance equals the inverse of second differences of the log-likelihood; a
  five-stage zoomed 41 by 41 grid on 131 records does not exceed the fit and
  agrees to 2e-4; on 400 instruments the interval fit gives `eta = 2.0186`
  against 2.2523 when the check time is taken as the event time (true 2); in
  400 seeded data sets of 150 instruments the biases of `log eta` and `log beta`
  are -0.0065 and 0.0075 (Monte Carlo standard errors 0.0025 and 0.0040) and the
  Wald coverage is 0.9575 and 0.960 (standard error 0.011).
- Brownian fit: closed-form estimates equal a Nelder-Mead maximization to 1e-5,
  the scores vanish, the drift is the total change over total time; in 400
  seeded sets the mean drift error is 0.0008 (standard error 0.0038) and the mean
  `sigma^2^` is 0.08836 against `sigma^2 (N - 1) / N = 0.087` (standard error
  0.0011).
- Stay probability: image and eigenfunction series agree to 3.3e-16 on eight
  parameter sets; the one-barrier closed form is reproduced to 5.6e-14 for a
  far lower barrier and, by reflection, a far upper barrier; reflection and
  shift invariance hold to 1e-13; a bridge simulation of 20000 paths agrees with
  `S(0.5) = 0.958250`, `S(1) = 0.786905`, `S(2) = 0.482393`, `S(4) = 0.177627`
  within 1.2 standard errors.
- Interval: `S(T) = target` to 1e-10 for targets 0.5 to 0.99 (0.9: 0.687449),
  one-barrier root to 1e-10, delta-method variance equal to a bisection
  gradient to 1e-6 relative, cap respected; coverage of the 95 % lower limit in
  400 seeded sets is 0.930 (standard error 0.011).
