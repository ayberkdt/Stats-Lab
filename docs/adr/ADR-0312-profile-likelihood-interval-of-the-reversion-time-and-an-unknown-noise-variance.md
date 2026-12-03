# ADR-0312: A profile-likelihood interval of the reversion time and an unknown noise variance of a mean-reverting bias

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.bias_reversion_estimate` fits the level, the reversion time and
the stationary spread of a mean-reverting sensor bias with Wald intervals on
the log scale and takes the noise variance of a reading as a known input. Two
items were listed as not started: a profile-likelihood interval of the
reversion time and an unknown noise variance. A Wald interval of a time
constant is poor for records that are short against it, and the noise variance
of a sensor is often not known.

No source was read for this change. The closed-form level, the profile, the
likelihood-ratio interval with open ends, the identification statement and the
Schur-complement covariance are derived here. Maximum likelihood, the
likelihood-ratio interval, generalised least squares, golden-section search,
Brent's method and Nelder-Mead are classical and were not read; the code relies
on no published result about them and the tests check each property against a
dense Gaussian likelihood, a brute-force maximization or seeded simulation.

## Decision

1. **New module `measurement.bias_reversion_profile` (layer 5)**, standard
   library only, using `measurement.bias_reversion_estimate`
   (`fit_bias_reversion`, `simulate_bias_readings`), `linalg` and
   `optimization`. It changes no existing module except the exports of
   `probstat.measurement`.
2. **Profile log-likelihood** `reversion_profile_log_likelihood`
   [EQ-MEAS-FUS-120]. The Kalman recursion is run on the readings and on a
   record of ones; the innovation variances do not depend on the level or the
   data, so the log-likelihood is a quadratic in the level and its maximum is
   the generalised least squares level (variance `1 / sum x_k^2 / S_k`). The
   spread is maximized over `log sigma` by a twelve-point grid, golden-section
   search and three Newton steps with central differences.
3. **Likelihood-ratio interval** `reversion_profile_interval`
   [EQ-MEAS-FUS-121]: `{tau : 2 (l_max - l_p(tau)) <= q}` with `q` the squared
   normal quantile (the chi-square quantile with one degree of freedom). Each
   end is found by geometric steps of 4 from the estimate and Brent's method on
   `log tau`. An end the profile does not reach within the limits (default
   0.02 times the smallest gap and 1000 times the span) is returned open (`0`
   or `inf`) with a flag; the first crossing is the end. `maximum_confirmed`
   reports whether any evaluated profile value exceeded the maximum of the fit.
   `reversion_interval_study` compares its coverage with the Wald interval.
4. **Unknown noise variance** `noisy_reversion_log_likelihood`,
   `fit_bias_reversion_unknown_noise`, `noisy_reversion_study`
   [EQ-MEAS-FUS-122], [EQ-MEAS-FUS-123]. The likelihood accepts `R >= 0`. The fit
   maximizes the level-profiled likelihood over `(log tau, log sigma, log R)`
   by Nelder-Mead and over `(log tau, log sigma)` with `R = 0`; if the
   interior maximum is not larger by more than `1e-8` the estimate is the
   boundary `R = 0` with `boundary = True` and no interval of `R`. The
   covariance is the inverse of the central-difference Hessian of the profile,
   which is the Schur complement of the full information.
5. **Identification.** `R` and `sigma` are separate only through the
   correlation of neighbouring readings. When `tau` is small against the gaps
   the likelihood depends on `sigma^2 + R` alone; the fit then reports the
   boundary and `identified = False`, and the total variance is the useful
   output (`total_variance`).

## Consequences

- The ends are those of the first crossing of the profile; a profile that
  falls below the threshold and rises again (several local maxima) is not
  followed. The check `maximum_confirmed` catches a fit that was not the global
  maximum of the profile along the search path only.
- The nominal coverage of the likelihood-ratio interval is not claimed. On the
  tested design both intervals fall short of 0.95 and the likelihood-ratio
  interval is closer. An open end contains everything beyond it, so a record
  short against the reversion time gives a wide or open interval rather than a
  falsely tight one.
- With `R` unknown the log of `R` is estimated low on the design below (mean
  `log(R_hat / R)` of -0.261 with standard error 0.079 over 80 records) and the
  Wald intervals of `tau`, `sigma` and `R` are wide (a lower end of 0.0046 for
  `R` in the example). The level interval uses the standard error given the
  covariance parameters, ignores their estimation and covers 0.85 of 80
  records. These are findings of a seeded run, not guarantees.
- The fit is a local optimizer (Nelder-Mead from two grid starts, restarted
  once) and is not proved global; the profile and the study report what they
  found.
- A confidence interval of `R` at the boundary, a likelihood-ratio interval of
  `sigma` or `R`, several sensors, a trending bias, an unknown reference, a
  non-stationary start and a bootstrap correction of the threshold are not
  covered.

## Verification evidence

`tests/test_measurement_bias_reversion_profile.py` (no roadmap fixture, so no
`FX-` identifier; 27 tests). The records marked "14 times" use 14 irregular
times with `R = 0.25`, level 0.4, `tau` 3.5 and `sigma` 1.2. Every number below
was computed by running the helpers of the test file or the test file itself.

- Profile (14 times): the level and its variance equal the dense solve to
  8.1e-16 absolute and 2.2e-16 relative; the profile equals a Nelder-Mead
  maximum of the dense likelihood to 1.1e-14 (`tau` = 0.5, 2, 8: -19.7235545808,
  -19.1462514740, -20.0950436447); at the estimate of `fit_bias_reversion` it
  equals its log-likelihood to 1.8e-14 (-16.2899788743, -19.0638449626,
  -20.1986721994); 49 grid values in `log tau` stay below that maximum; a
  maximization of the profile over `log tau` reaches it to 1e-7; with `tau`
  held, `fit_bias_reversion` agrees with the profile to 1e-7; a known reference
  only shifts the record.
- Interval: the threshold for 0.95 is 3.8414588207 and `erf(sqrt(q / 2))`
  returns the level to 2.2e-16. At the ends of the intervals of seeds 3 and 11
  the brute-force deviance is 3.84145881 to 3.84145885 (threshold 3.84145882):
  (0.6033, 75.4169) against the Wald interval (0.5579, 14.7290), and (0.4860,
  131.5575) against (0.4207, 20.3029). Points 2 % inside the ends have a
  deviance below the threshold and 2 % outside above it; the deviance rises
  monotonically along grids on both sides of the estimate. Twenty unit-spaced
  readings of pure noise leave both ends open (seeds 1 and 4); 24 readings of
  a slow bias (`tau` 200) give (8.1878, 4428.36) and, with `upper_limit =
  100`, an open upper end with the same lower end; 150 readings give (4.6634,
  29.8068) against the Wald interval (4.0618, 20.2173) for the estimate 9.0619
  (true 5).
- Interval coverage (40 unit-spaced readings, `R = 0.25`, `tau` 5, `sigma`
  1.2, seeds from 100): over 24 records the likelihood-ratio interval covers
  0.9167 and the Wald interval 0.8333 (test band: likelihood-ratio within three
  Monte Carlo standard errors of 0.95, standard error 0.044). Larger runs, not
  tests: 60 records 0.9333 and 0.8667; 120 records 0.9333 and 0.8500 with seven
  open lower ends.
- Free noise: the log-likelihood equals `reversion_log_likelihood` and the
  dense density to a relative 2.2e-16 at three parameter sets (14 times:
  -16.78552491, -20.47856262, -17.51947639), and at `R = 0` the dense density to
  2.2e-16 (-15.62029043). With `tau = 1e-3` the splits of `sigma^2 + R` give
  values equal to 0 and 2.5e-12 and equal the white-noise density with variance
  1.25; at `tau = 2` two splits differ by 0.978.
- Fit (60 readings at spacing 0.5, `R = 0.25`, level 0.4, `tau` 3, `sigma`
  1, seed 500): level 0.04946, `tau` 2.3178 (0.8277, 6.4903), `sigma` 1.1048
  (0.7487, 1.6303), `R` 0.06705 (0.004620, 0.9731), log-likelihood
  -66.69614420 against -68.44012204 for the fit with `R` held at 0.25. The
  covariance equals the block of the inverse of the central-difference
  Hessian of the full dense likelihood within 2e-3 of the standard
  deviations; a four-parameter Nelder-Mead of the dense density (30
  readings, -33.6306723644955) does not exceed the fit by more than 1e-8; the
  level standard error equals the dense generalised least squares one to 1e-9.
- Boundary and identification: negligible noise (`R = 1e-12`, seed 1) gives
  `R = 0` flagged, `tau` 2.6164, `sigma` 0.9438, -47.83339295 equal to the
  dense density at `R = 0`; 40 unit-spaced readings of a bias with `tau` 0.1
  (seeds 1 and 2) give the boundary, `identified = False`, and a total variance
  within 5 % of the variance of the readings (1.17332 against 1.17293, and
  1.29398 against 1.29398).
- Study (60 readings at spacing 0.5, seeds from 500): over 16 records 15 are
  interior and identified; coverage 0.9333, 1.0 and 1.0 for `tau`, `sigma` and
  `R`, within three standard errors of 0.95 (standard error 0.056), and a mean
  `log(R_hat / R)` of -0.499 with standard error 0.252, within three standard
  errors of zero. A run of 80 records, not a test: 5 boundary records,
  coverage 0.9333, 0.9467, 0.9733 and 0.85 for `tau`, `sigma`, `R` and the
  level, mean `log(R_hat / R)` -0.261 with standard error 0.079.
- Runs: 27 tests pass under Python 3.12 (pytest) and 3.11 (unittest).
