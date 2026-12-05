# ADR-0284: A shared gamma frailty for interval-censored records and a checked replacement policy with an imperfect check and downtime

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0232 added the interval-censored Weibull time to out-of-tolerance and
ADR-0271 added covariates that change in time, a cure fraction and the age
replacement policy with periodic checks. Two items were left open: instruments
that belong to one group (a lot, a laboratory, a site) go out of tolerance
together more often than independent instruments do, which the fit of
independent records cannot express, and the checked policy assumed that a
check always finds a failure that has happened and that a replacement takes no
time.

No source was read for this change. The interval-censored likelihood, the
Laplace transform of the gamma law and the renewal-reward theorem are standard
and are labelled as not read; the marginal likelihood of a group by the Laplace
transform, its scores, the boundary rule of the fit, the expected cycle of the
imperfect-check policy with downtime and its cost rate are derived here and
checked by independent routes in the tests.

## Decision

1. **A new module `measurement.traceability.oot_frailty_imperfect` (layer 5)**, standard
   library only, that imports `measurement.traceability.oot_covariates_modes`,
   `measurement.traceability.oot_cure_checked`, `measurement.traceability.oot_interval_brownian` and
   `measurement.traceability.oot_noisy_replacement` without changing them:
   - `frailty_weibull_loglikelihood`, `frailty_weibull_scores`,
     `fit_frailty_weibull`, `FrailtyWeibullFit`: the Weibull model with a
     gamma frailty of mean one and variance `theta` shared by the instruments
     of a group, interval, exact and right-censored records, the marginal
     likelihood of a group from the Laplace transform of the gamma law
     [EQ-MEAS-TRC-070], its analytic scores and the maximum likelihood fit with
     a boundary rule [EQ-MEAS-TRC-071];
   - `ImperfectCheckCosts`, `imperfect_checked_cycle`, `ImperfectCheckedCycle`,
     `imperfect_checked_cost_rate`, `optimal_imperfect_checked_age`,
     `OptimalImperfectCheckedAge`, `simulate_imperfect_checked_replacement`:
     replacement at an age or at a check that finds the failure with
     probability `p`, with a downtime after a detected failure and another
     after the replacement at the age [EQ-MEAS-TRC-072], [EQ-MEAS-TRC-073].
2. **The existing models are the special cases.** At `theta = 0` the
   marginal likelihood is `interval_weibull_loglikelihood` and the fit with
   `theta` held at zero is `fit_interval_weibull`; the likelihood tends to it
   linearly in `theta` and a fit with `theta` held at 1e-9 agrees with it to
   1e-9 relative. At `p = 1` and no downtime the cycle, the cost rate and the
   optimal age equal those of `checked_expected_cycle`,
   `checked_age_replacement_cost_rate` and `optimal_checked_age`; with
   `p = 1`, no undetected cost and an interval that tends to zero the cost
   rate tends to `age_replacement_cost_rate` with downtime.
3. **The group likelihood is an alternating sum.** The product of the `m`
   interval terms of a group is expanded into `2^m` signed terms, which is
   exact but loses digits when the intervals are narrow. A group with more
   than sixteen finite-interval records, or one whose terms cancel by more than
   seven digits, is refused with a message; it is not evaluated approximately.
   Exact and right-censored records add no terms.
4. **The frailty variance can sit at the boundary.** The fit starts from the
   fit without frailty and two values of `theta`, searches `theta` in
   `[1e-5, 1e3]` and, if no interior point beats the fit without frailty,
   reports `theta = 0` with `at_boundary` and the parameters of the ordinary
   fit. The scale and shape are conditional on the frailty, and the marginal
   survival of a new instrument is `(1 + theta H)^(-1/theta)`.
5. **The imperfect check is a per-check probability.** A failure is found at
   each check after it independently with probability `p`; a check at the age
   counts. The expected cycle follows from a recursion over the checks and,
   without an age limit, a closed geometric tail; the undetected time is the
   cycle length minus `E[min(X, T)]`.
6. **The cost rate can jump at a check.** With different downtimes after a
   detected failure and after the replacement at the age, the check at the age
   moves a share `p G_m` of the cycles from one downtime to the other, so the
   cost rate jumps at every multiple of the interval besides its kink. The
   optimal age search returns the limit from the left when the jump is upward,
   which `at_check` flags. For `p = 0` the rate falls monotonically towards the
   undetected cost rate and the search is refused.

## Consequences

- The variance of the frailty is identified from groups of two or more
  records. With groups of one record it is confounded with the shape.
- Ignoring a frailty of variance 0.6 makes the fitted shape too small by a
  factor `exp(-0.22)` in the seeded study.
- A likelihood ratio test of `theta = 0` has a non-standard null distribution
  at the boundary; only the statistic is reported.
- Groups of narrow intervals cannot be fitted by the exact expansion. A
  quadrature over the frailty would handle them and is not provided.
- A policy with an imperfect check lengthens the cycle and raises the
  undetected time; its rate is not that of a perfect check at a longer
  interval. The detection probability is an input, not estimated, and a
  failure that is missed at one check is as likely to be missed at the next.
- A frailty that depends on covariates, a non-gamma frailty (a positive-stable
  or log-normal law), dependence between the frailty and the checks, a
  detection probability that depends on the age of the failure, a downtime
  that depends on the cause and an optimal interval jointly with the age are
  not provided.

## Verification evidence

`tests/test_measurement_oot_frailty_imperfect.py` (no roadmap fixture; oracles
recomputed in the tests; 22 tests, about 9 s after the package import):

- Likelihood: the marginal log-likelihood of four groups of 11 records of every
  kind equals the integral over the frailty at four parameter sets (relative
  differences 6.6e-16, 4.2e-16, 6.7e-16 and 4.3e-16) and a group of one record
  equals the Burr closed form (1.1e-16). At `theta = 0` it equals
  `interval_weibull_loglikelihood` and for `theta` = 1e-4, 1e-5, 1e-6 and 1e-9
  it differs by -1.0699e-4, -1.0698e-5, -1.0698e-6 and -1.0698e-9 (first order).
  The scores equal central differences to 1.4e-8 relative at three parameter
  sets. A group of 17 interval records and a group of six intervals of width
  1e-4 are refused.
- Fit: on 40 seeded groups of three records (truth 2, 1.8, 0.6) the fit is
  `eta = 1.96122`, `beta = 1.77536`, `theta = 0.471107`, log-likelihood -249.0344
  against -256.8655 without frailty, largest score 5.5e-12, equal to a
  Nelder-Mead maximization to 2.3e-13 with a covariance equal to the inverse of
  second differences to 2.3e-6. With `theta` held at 1e-3, 1e-4 and 1e-5 the log
  scale differs from the fit without frailty by 8.35e-4, 8.37e-5 and 8.37e-6;
  at 1e-9 by 8.4e-10 relative; at zero by less than 1e-12. Thirty antithetic
  pairs give the boundary and the ordinary fit (`eta = 2.05118`,
  `beta = 1.45195`, differences 0). In 36 seeded sets of 60 groups of four
  records the errors of the log parameters have means 0.0197, 0.0042 and -0.0451
  (standard errors 0.0140, 0.0118 and 0.0568), the Wald intervals cover 33, 33
  and 35 times, and the fit ignoring the frailty has a `log beta` error of
  -0.2204 (0.0123). The marginal survival equals a quadrature at four times
  (3.3e-16).
- Policy: the cycle (operating length, undetected time, detection
  probability, cost and total length) equals a double sum over the interval of
  the failure and the check that finds it at six parameter sets (2.9e-16
  relative, 6.7e-16, 2.2e-16, 1.7e-16 and 2.7e-16) and, for no age limit, at
  two sets (4.3e-16). At `p = 1` and no downtime the cycle and the cost rate
  equal the perfect-check policy at six sets (1.1e-16), and the optimal age
  equals `optimal_checked_age` (0.913368, 0.9 and 0.8, cost rates 3.74499,
  3.76902 and 6.41128). With `tau = T / 2^j` the rate differs from the classical
  rate with downtime (4.50984) by -0.05280, -0.01352, -0.003401 and -0.000852.
  Four seeded renewal simulations of 150000 cycles are within 2.28, 0.32, 0.15
  and 1.29 standard errors of the formula. The optimal ages 0.918186, 0.9 (at a
  check), 0.864595 and 4.05586 are not above an exhaustive scan (differences
  -8.8e-8, -4.7e-14, -9.3e-9 and -2.7e-9). The rate jumps by 3.275e-4 at a
  check when the downtimes are 0.2 and 0.1 and by 1.1e-12 when they are equal.
