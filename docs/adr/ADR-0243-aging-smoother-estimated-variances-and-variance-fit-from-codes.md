# ADR-0243: An aging smoother, estimated variances and a variance fit from codes

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0234 added a Kalman filter for a stochastic aging rate of the sensitivity
and the maximum-likelihood fit of a variance function `a + b x^2` from repeated
readings. It left four items open: a smoother (a past sensitivity given later
readings), estimates of the process variances and of the noise variance
(the filter returned only the log-likelihood of the innovations for a user to
maximize), and a fit of the variance function from readings that are rounded
to a code step, where the likelihood of the readings as real numbers is wrong
when the step is not small against the standard deviation.

No source was read for this change. Every formula is derived here and checked
by an independent route in the tests; the smoother and filtering references in
the references file are named as general references only.

## Decision

1. **A new module `measurement.signal.instrument_chain_estimation` (layer 5)**,
   standard library only, that imports `measurement.signal.instrument_chain_inference`
   without changing it:
   - `aging_smoother`: the fixed-interval Rauch-Tung-Striebel recursion on the
     output of `aging_filter`, with a Moore-Penrose inverse of the predicted
     covariance so that a prior of rank one is allowed [EQ-MEAS-INST-030];
   - `fit_aging_variances`: maximum likelihood of the process variance of the
     sensitivity, of the rate and of the noise variance (any subset) from the
     innovations likelihood, over the log variances by a Nelder-Mead search,
     with a refit at zero deciding whether a process variance is a boundary
     estimate [EQ-MEAS-INST-031];
   - `aging_variance_intervals` and `aging_variance_study`: Wald intervals on
     the log scale from a central-difference Hessian, and a seeded study of
     bias and coverage [EQ-MEAS-INST-032];
   - `quantize_readings`, `code_log_likelihood`, `code_profile_log_likelihood`
     and `fit_variance_from_codes`: the likelihood of codes from interval
     probabilities with a free mean per level, and the fit of `(a, b)`
     [EQ-MEAS-INST-033];
   - `quantization_bias_study`: the fit of the codes, the fit of the rounded
     values as if they were readings and the fit of the unrounded readings on
     the same simulated records [EQ-MEAS-INST-034].
2. **Boundary estimates are labelled and have no interval.** A process variance
   whose estimate is zero is listed in `boundary`; the intervals of the other
   parameters are conditional on it.
3. **The code likelihood is a separate function from the continuous one.**
   `fit_variance_function` is unchanged; the two agree as the step goes to
   zero, which is a test.

## Consequences

- The log-likelihood of the innovations is maximized by a local simplex search
  started at the variances of the given model; a likelihood with several
  maxima is not detected, and the parameters are accurate to about 1e-7
  (relative), not to machine precision.
- The sensitivity and rate process variances are weakly separated by a record
  of tens of readings: the sensitivity variance is a zero estimate in 7 and the rate variance in 2 of 30 simulated
  records of 60 readings, and the Wald intervals of 16 readings span two to
  three orders of magnitude. The coverage of the intervals is conditional on
  an estimate off the boundary and is a diagnostic, not a guarantee.
- The code likelihood is for the variance function of repeated readings at
  levels with a free mean per level. The aging model with rounded readings
  (a state-space likelihood with interval-censored observations) is not
  provided; the filter and the smoother treat readings as real numbers.
- Maximum likelihood with a free mean per level is biased downward by the
  factor `(n_i - 1) / n_i`; neither fit corrects it.
- Pressure and loading as named inputs of the response and uncertain inputs
  propagated through the study object remain open.

## Verification evidence

`tests/test_measurement_instrument_chain_estimation.py` (no roadmap fixture;
oracles recomputed in the tests):

- Smoother against the dense Gaussian conditioning of the stacked states, three
  models and 1, 2, 4 and 7 readings: largest absolute differences 3.8e-15 for
  the means and 1.3e-16 for the covariances (asserted 1e-10); with three blind
  readings 6.7e-16 and 9.8e-17; with a rank-one prior (pseudo-inverse branch)
  6.7e-16 and 1.3e-17; with a known state the smoothed covariance is exactly
  zero. Zero process variance equals the closed-form Bayesian regression at
  every time (asserted 1e-11 and 1e-10, relative). Smoothing never increases
  the variance of the sensitivity or the rate.
- Seeded smoothing (1500 records, seed 77, three models): standardized error
  of the smoothed sensitivity at the sixth reading has means -0.0022, -0.0015
  and -0.0220 (standard error 0.0258), variances 1.070, 1.070 and 1.037
  (0.0365) and 90 % coverage 0.890, 0.889 and 0.893 (0.0077).
- Variance estimation: the maximized log-likelihood equals the dense log
  marginal likelihood to 2.5e-14; no point of a 13 by 13 by 13 grid beats the
  fit (40.64337) and the best grid point is the fit; the score in each log
  variance is 2.4e-9, -2.1e-8 and -9.3e-8; with a known state the noise
  variance equals the mean square residual to 2.3e-10 (relative); a record
  without rate noise gives a zero rate variance and the profile over a fixed
  rate variance stays below the fit by 0.0024 to 6.62.
- Intervals: the standard errors of the log variances equal those of a
  finite-difference Hessian of the dense log-likelihood (another step) to
  8.2e-6, 1.0e-5 and 5.7e-6 (relative, asserted 1e-4). Study (30 records of 60
  readings, seed 11, level 0.9): bias -1.4e-5, -1.3e-6 and 3.3e-5 with
  standard errors 6.4e-5, 2.8e-6 and 1.34e-4; coverage 0.957, 0.929 and 0.900
  over 23, 28 and 30 replications with an interval (standard errors 0.043,
  0.049 and 0.055); zero estimates in 7, 2 and 0 replications.
- Code likelihood: equals `NormalDist.cdf` differences to 4.3e-16, sums to one
  to 1e-12, cells up to 28.75 standard deviations in the tail agree with their
  mirror image exactly and with Simpson integration to 2.2e-11; the remainder
  after the midpoint `h^2` term falls by 17 and 13 when `h` is halved.
- Fit from codes: against the continuous fit of the rounded values the offset
  differs by 2.3e-4, 2.4e-6 and 2.9e-7 for `h = 1e-2, 1e-3, 1e-4` (relative, the
  last at the floor of the search); against a grid with golden-section level
  means the profile at the fit agrees to 1.4e-14 and no grid point is higher;
  a spread that falls with the level gives the boundary `b = 0`.
- Bias study (24 records, seed 3, `h = 0.6`, truth `(0.04, 0.02)`): the paired
  difference of `a` to the unrounded fit is -0.0026 (standard error 0.0037) for
  the code likelihood and 0.0252 (0.0038) for the rounded values, against the
  classical `h^2 / 12 = 0.030`; the code fit ended on a boundary in 9 of 24
  records.
