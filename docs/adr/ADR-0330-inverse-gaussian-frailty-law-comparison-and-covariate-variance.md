# ADR-0330: An inverse Gaussian shared frailty for interval-censored records, a comparison with the gamma frailty and a gamma frailty with a covariate-dependent variance

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0284 gave a Weibull time to out-of-tolerance for groups of instruments that
share a gamma frailty, with interval-censored records and a marginal likelihood
obtained from the Laplace transform of the gamma law. Its stated limits were a
frailty that is gamma and a variance that is the same for every group, and its
fit reported `converged` from the stopping rule of the iteration.

No source was read for this change. The Laplace transform and the density of the
inverse Gaussian law, the chi-square law and Newton iteration with a ridge are
classical and are labelled as not read. The moments `E[Z^k exp(-s Z)]` with their
polynomial and its coefficients, the derivatives in `s` and in the variance, the
marginal likelihood and scores of a group, the convergence and boundary report
and the scores of the covariate model are derived here and checked by
independent routes in the tests.

## Decision

1. **A new module `measurement.traceability.oot_frailty_inverse_gaussian` (layer 5)**,
   standard library only, that imports `measurement.traceability.oot_frailty_imperfect`,
   `measurement.traceability.oot_covariates_modes` and `measurement.traceability.oot_interval_brownian`
   without changing them:
   - `inverse_gaussian_frailty_moment` and
     `inverse_gaussian_frailty_density`: the law of mean one and variance
     `theta`, `E[Z^k exp(-s Z)] = phi(s) p_k(u)` with a polynomial of positive
     coefficients, evaluated in logarithms [EQ-MEAS-TRC-120];
   - `inverse_gaussian_frailty_loglikelihood` and
     `inverse_gaussian_frailty_scores`: the marginal log-likelihood of groups by
     the same expansion into `2^m` signed terms as the gamma module and its
     analytic scores in `(log eta, log beta, log theta)` [EQ-MEAS-TRC-121];
   - `fit_inverse_gaussian_frailty` and `InverseGaussianFrailtyFit`: the
     maximum-likelihood fit with the boundary `theta = 0`, three starts and a
     convergence report [EQ-MEAS-TRC-122];
   - `compare_frailty_laws` and `FrailtyLawComparison`: the two laws fitted to
     the same records, their log-likelihoods and the marginal survival of a new
     instrument [EQ-MEAS-TRC-123];
   - `gamma_frailty_covariate_loglikelihood`,
     `gamma_frailty_covariate_scores`, `fit_gamma_frailty_covariate` and
     `GammaFrailtyCovariateFit`: a gamma frailty with
     `log theta_g = a + b x_g` [EQ-MEAS-TRC-124].
2. **Convergence is decided from the scores, not from the stopping rule.** The
   fit reports `converged = True` only if every score is below 1e-6, the observed
   information is positive definite and the variance is not within 1e-3 (in the
   log) of an edge of the search range `[1e-5, 1e3]`. A step that is cut by the
   range, a stall with a large score and a singular information therefore give
   `converged = False` with a plain statement in `notes`. The iteration of this
   module is Newton with a ridge, because the damped Newton iteration of
   `oot_covariates_modes` crawled for about 2000 evaluations from a start at a
   small variance where the log-likelihood is not concave, without converging; a
   fall of at most 1e-11 relative is accepted when the largest score shrinks,
   because near the maximum the log-likelihood is only known to about that
   precision (an earlier version that required no fall stopped with scores of
   1e-6 to 1e-5 in four of 16 seeded sets).
3. **Three starts, and the agreement is reported.** The fit runs from `theta`
   = 0.02, 0.3 and 1.5, reports the best, and gives how many starts reached its
   log-likelihood within 1e-6 (`n_agree` of `n_starts`). A fit with the variance
   held has one start and says so in `notes`. A local maximum that none of the
   starts reaches is not excluded.
4. **The boundary is confirmed by a slope.** If no interior point beats the fit
   without frailty the fit is reported at `theta = 0`, with the one-sided slope
   `d ell / d theta` at `1e-5` (the other parameters of the fit without frailty);
   a positive slope marks the boundary as unconfirmed and gives
   `converged = False`.
5. **No test between the two laws.** The gamma and the inverse Gaussian frailty
   with the same mean and variance are not nested and have the same number of
   parameters; the comparison gives the log-likelihoods, their difference and the
   marginal survival of a new instrument under each, and says that the
   difference is descriptive.
6. **The covariate model reuses the gamma group likelihood.** The score in
   `log theta_g` of a group is the one of ADR-0284, and the chain rule gives the
   scores in `a` and `b`; the fit has four starts, a boundary rule (the fit
   without frailty when nothing beats it), the likelihood-ratio statistic of the
   slope against the common-variance fit (not tested against a chi-square law
   here) and the same convergence rule.
7. **The shared Newton iteration no longer calls a vanishing step convergence.**
   `_maximize` of `measurement.traceability.oot_covariates_modes` set `converged = True` when a
   step fell below `1e-13` of the scale, whatever the score; when the line search
   runs into a region where the likelihood is refused the steps shrink to nothing
   with the score unchanged (a one-dimensional rising function refused from 1 on
   ended at 0.99999999999985 with score 1 and `converged = True`). The branch now
   takes the same tolerance as the refused-step branch of the function, a largest
   score below `1e-6`. `fit_frailty_weibull` also leaves the loop over its two
   starts only if the score is small, so a false flag no longer skips the start at
   `theta = 0.02`. `compare_frailty_laws` flags a gamma fit whose largest score is
   not below `1e-6` or whose information is missing, whatever its flag. The
   change reaches the six call sites in `oot_covariates_modes`, `oot_cure_checked`,
   `oot_frailty_imperfect` and `oot_shape_replacement`; the test files of all four
   pass on Python 3.12 (pytest) and 3.11 (unittest) without any assertion changed.
8. **The cancellation guard is `1e-9`.** The signed sum of a group is refused if it
   is below `1e-9` of the sum of the term magnitudes (the gamma module keeps
   `1e-7`). The tests of EQ-MEAS-TRC-121 give the measured error at that guard.

## Consequences

- With `theta` small the two frailty laws are almost the same: their Laplace
  transforms agree to first order in `theta` and differ by `-theta^2 H^3 / 6` in
  the logarithm. The comparison separates them only for a variance of the order
  of one or more, and then only with many groups.
- The fit of the inverse Gaussian law costs about 0.4 to 0.7 s for 30 to 40
  groups of three or four records, as the signed sums have `2^m` terms; a group
  with exact records is more costly through the polynomial (the order of the
  moment is the number of exact records, up to hundreds, in logarithms).
- The variance is weakly identified: in 10 seeded sets of 30 groups the standard
  deviation of the estimates of `log theta` was 1.40 times the mean standard error
  (Monte Carlo error 0.33), the mean error of `log theta` -0.068 (0.320) and in
  a longer run of the generator of `test_seeded_estimates_and_standard_errors`
  (truth `eta = 2`, `beta = 1.8`, `theta = 0.6`, 30 groups of four records on
  checks every 0.5 up to 4) for 80 sets drawn one after the other from one
  `random.Random(77)`, with the one boundary fit excluded, the mean error was -0.199
  with Monte Carlo error 0.083 (2.4 errors from zero), so a bias of the log variance
  of the order of 0.2 at this size is not excluded; the ratios of spread to mean
  standard error in that run were 1.00, 0.87 and 1.02 (errors 0.08, 0.07 and 0.08)
  for `log eta`, `log beta` and `log theta`. The ratio window of the test is on the
  log scale, `|log r| < 2 / sqrt(2 (R - 1))` = 0.471 for `R = 10`, narrower than a
  factor of two.
- A group is limited in practice not by the cap of sixteen interval records but by
  the cancellation guard. On checks every 0.5 up to 4 with `eta = 2`, `beta = 1.8`,
  `theta = 0.6` (groups drawn one at a time from one `random.Random(8)` with the
  generator of the tests, 40 per size) all groups of 6 and 8 records were evaluated
  (largest error against the integral over the frailty 3.1e-10 and 2.8e-8 absolute),
  36 of 40 groups of 10 and 38 of 40 of 12 were refused, and at the former guard
  `1e-7` 27 of 40 groups of 8 had been refused. The practical limit is about 8 to 9
  interval records per group for the inverse Gaussian likelihood and about 7 for the
  gamma one, so `compare_frailty_laws` needs groups of at most about 6 interval
  records on such checks.
- The shared-frailty variance is only identified from groups of two or more
  records, and in groups of one it is confounded with the shape through the
  marginal law; the fit of such data is poor and sometimes at an edge, which the
  convergence report says.
- A defect that this work met in the gamma fit (six groups of three identical exact
  times, 0.3, 1, 2, 3, 0.7 and 1.5, reported `converged = True` with `theta = 69.9`
  and a largest score of 8.08) came from the shared iteration and is corrected by
  decision 7; the fit now reports `converged = False` for those records.
- The slope of the covariate model is biased upward at the size of the guide
  example: over 100 sets of the generator of `GammaCovariateTests` (50 groups of
  four records, covariates -1, -0.5, 0, 0.5, 1 repeated, truth `eta = 2`, `beta = 1.8`,
  `theta_g = 0.5 exp(0.9 x_g)`, sets drawn one after the other from one
  `random.Random(4242)`) the mean slope was 1.131 against 0.9 (Monte Carlo error
  0.058, about 4 errors, an upward bias of about 0.23); the standard error is
  calibrated (standard deviation of the estimates 0.576, mean standard error 0.559). The fit of the guide seed,
  `b = 2.01` and `theta(1) = 2.31` against the truth 0.9 and 1.23, is 1.8 standard
  errors from the truth.
- A covariate variance model has `a` and `b` that are only separately identified
  when the covariate varies; with a constant covariate the fit reaches the gamma
  log-likelihood with an arbitrary split of `a + b x`.
- The covariate model is gamma only; an inverse Gaussian frailty with a
  covariate-dependent variance, a covariate that changes within a group, a
  frailty for groups of narrow intervals by quadrature, and a test between the two
  laws are not provided.
- The tests take about 16 s after the package import on Python 3.12 and 13 s on
  3.11 (loaded machine).

## Verification evidence

`tests/test_measurement_oot_frailty_inverse_gaussian.py` (no roadmap fixture;
oracles recomputed in the tests; 35 tests):

- Law: the Laplace transform equals the integral of the density for `theta` =
  0.05, 0.7, 3 and `s` = 0, 0.01, 0.3, 2, 25 to 2.1e-15 relative and the closed form
  to 3.5e-15; the moments of order 0 to 6 equal the integrals to 2.6e-15 and a
  recursion re-derived in the test to 2.2e-15; order 40 equals the recursion to
  4.8e-16 and order 150 is finite (5.28e18 at `s = 40`, `theta = 0.4`); the
  density integrates to one with mean one and variance `theta`; at `H = 1.3` the
  difference of `log phi` and the gamma value is -3.557e-5 and -3.651e-7 for
  `theta` = 0.01 and 0.001 against `-theta^2 H^3 / 6` = -3.662e-5 and -3.662e-7; the
  test sampler (seed 9, 20000 draws) has mean 1.00434 (standard error 0.00632)
  and variance 0.80521 (0.02098) for `theta = 0.8`.
- Likelihood: against the integral over the frailty at four parameter sets
  (relative 6.6e-16, 8.5e-16, 1.7e-15 and 2.8e-16) and for a group of 30 exact
  times (1.6e-16); closed forms of one record (0, 3.3e-16 and 3.3e-16 absolute);
  `theta = 0` equal to the interval-censored likelihood (-15.8266), differences
  from it of -1.0697e-4, -1.0698e-5 and -1.0698e-6 at `theta` = 1e-4, 1e-5, 1e-6
  (ratios 9.9993 and 9.99993) and equal to the gamma differences to 1.3e-5 and
  1.3e-6 relative; scores against central differences to 1.9e-8 relative.
- Fit: 40 seeded groups of three records give `eta = 2.16574`, `beta = 1.85583`,
  `theta = 0.598521`, log-likelihood -249.8915 against -254.5832 without frailty,
  largest score 4.9e-13, three of three starts agreeing, Nelder-Mead difference
  -7.1e-13, covariance times second-difference information within 4.1e-6 of the
  identity and the marginal survival within 3.8e-16 of the integral; held
  variances 1e-3, 1e-4, 1e-5 move the log scale by 6.76e-4, 6.78e-5 and 6.78e-6;
  thirty antithetic pairs give the boundary with slope -17.185 (quotient
  -17.186) and `converged = True`; two groups of four identical records give
  `theta` = 999.999999998, `converged = False`, no covariance and a note naming
  the edge; in 10 seeded sets of 30 groups of four records every estimate of
  `log eta` and `log beta` is within four standard errors of the truth (largest
  1.69 and 2.72) and the ratios of the spread of the estimates to the mean
  standard error are 1.19, 1.31 and 1.40 with Monte Carlo errors 0.28, 0.31 and
  0.33.
- Comparison: log-likelihoods -254.5832, -249.9573 (gamma, `theta` = 0.401018) and
  -249.8915 (inverse Gaussian), difference 0.0658 (one data set, not tested);
  marginal survival at 0.5, 1, 2 and 4 of 0.9367, 0.7983, 0.4851, 0.1403 (gamma)
  and 0.9374, 0.7998, 0.4910, 0.1400 (inverse Gaussian), each equal to its own
  frailty integral to 4.0e-16; the boundary case gives equal curves.
- Covariate model: 50 seeded groups, the log-likelihood equal to the sum of the
  public gamma group likelihoods and, for `b = 0`, to the common gamma
  likelihood (both relative 0), scores against central differences to 3.9e-8,
  the fit `a = -1.1717`, `b = 2.0107` (standard errors 0.4708 and 0.6316) with
  log-likelihood -393.9875, all four starts agreeing; the held `b = 0` fit
  equal to the gamma fit (-402.5872) and a likelihood-ratio statistic of the slope
  of 17.199; a constant covariate reaches the gamma log-likelihood to 9e-13.
- Added after review: five groups of eight records on checks every 0.5
  (`random.Random(8)`) equal the integral over the frailty to at most 1.4e-8
  absolute; the boundary slope -17.18541 equals the second difference of the
  product of the conditional terms at `z = 1` (-17.18565, 1.4e-5 relative); six
  groups of three identical exact times give `theta` at the upper edge, three
  starts with fewer than three agreeing, `converged = False`, and a comparison
  that flags both fits; a boundary with an unknown slope gives `converged = False`;
  the density at 1e103 is 0; the covariate model at the boundary has
  `loglik_b_zero` equal to the log-likelihood without frailty and a statistic 0.
  The ratio window is `r` in (0.62, 1.60) and the observed ratios are 1.19, 1.31
  and 1.40.
- Shared iteration: `tests/test_measurement_oot_covariates_modes.py` (a
  one-dimensional function refused from 1 on gives `converged = False` with score 1,
  and a quadratic still converges) and `tests/test_measurement_oot_frailty_imperfect.py`
  (the six identical-time groups give a largest score above 1 and
  `converged = False`); the four test files of the modules that call `_maximize`
  (26, 25, 23 and 22 tests) pass on Python 3.12 (pytest) and 3.11 (unittest).
- Python 3.12 and 3.11: all 35 tests of the new file pass on both.
