# ADR-0322: A detection probability that depends on the number of earlier checks and its estimation from check histories

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0284 gave the cost rate and the optimal age of age replacement with
periodic checks that find a failure with a constant probability and a
downtime; ADR-0305 let the probability depend on the time since the failure.
A check that misses a failure may be more likely to miss it again (a failure
that hides itself, an operator who stops looking) or less likely (a drift that
grows), so the probability can depend on how many checks the failure has
already passed undetected. ADR-0305 listed that dependence, and estimating the
probabilities from data, as not provided.

No source was read for this change. The renewal-reward theorem, maximum
likelihood with the inverse observed information and the boundary law
`(chi2_0 + chi2_1) / 2` of a likelihood-ratio statistic are classical and are
labelled as not read. The cycle with a count-dependent probability, the
probability of a check history, the order conditions of identifiability and the
projected Newton search are derived here and checked by independent routes in
the tests. No published method is implemented under its name.

## Decision

1. **A new module `measurement.traceability.oot_check_count_detection` (layer 5)**, standard
   library only, that imports `measurement.traceability.oot_frailty_imperfect`,
   `measurement.traceability.oot_cure_checked`, `measurement.traceability.oot_covariates_modes` and
   `measurement.traceability.oot_noisy_replacement` without changing them:
   - `CheckCountDetection`: a table `p_1, ..., p_J` with the last value held,
     the constant table and two stated families, `p_n = 1 - (1 - p_1) rho^(n-1)`
     and `p_n = p_1 rho^(n-1)` for `rho` in `[0, 1]`, truncated at a stated
     length and then held [EQ-MEAS-TRC-110];
   - `check_count_cycle`: the expected operating length, cycle length,
     undetected time, probabilities of failure and of detection and expected
     cost, by a forward recursion over the checks whose state is the number of
     checks the undetected failures have passed, with a closed tail for an
     infinite age [EQ-MEAS-TRC-110];
   - `check_count_cost_rate`, `optimal_check_count_age` and
     `simulate_check_count_replacement` [EQ-MEAS-TRC-111];
   - `CheckHistory`, `simulate_check_histories` and
     `check_history_loglikelihood`: the number of checks of an item and whether
     the last one found a failure; the probability of a history as a sum over
     the failure cell and the detection index [EQ-MEAS-TRC-112];
   - `fit_check_count_detection`, `fit_fading_detection`, `CheckCountFit`,
     `detection_trend_test` and `DetectionTrendTest`: the maximum likelihood by
     a projected damped Newton iteration on central differences, the
     covariance from second differences and a likelihood-ratio test of a
     constant probability against `p_n = p_1 rho^(n-1)` [EQ-MEAS-TRC-113].
2. **The count is the number of checks since the failure**, not the calendar
   index of the check and not the time since the failure: a failure in the cell
   `i` meets the counts `1, 2, ...` at the checks `i, i + 1, ...`. With a table
   of equal values the cycle, the cost rate and the optimal age are those of
   `imperfect_checked_cycle`, `imperfect_checked_cost_rate` and
   `optimal_imperfect_checked_age`; the result types are those of
   `oot_frailty_imperfect`.
3. **What the histories identify.** A history is the number of checks made and
   whether the last found a failure; the failure time is never seen. The only
   numbers the histories carry are the probabilities `f_1, ..., f_M` of being
   found at the checks `1, ..., M` (`M` the largest number of checks). The fits
   therefore refuse histories with no find, with `M` below the number of
   parameters (a necessary condition of identifiability) and with too few
   finds for the number of parameters (a minimum-sample rule, not an
   identifiability condition), and refuse a singular information away from the
   boundary. A parameter driven to the edge of its search box (a detection
   probability to 0 or 1, `rho`, the scale or a lifetime shape above about 33
   or below 0.03) is reported with `at_boundary` and no covariance. With one
   check per item only `F(tau) p_1` is identified. Passing the refusals does
   not guarantee identification; the maximum is the best of five local
   searches (three for the fading model) and is not certified global; the
   lifetime and
   the probabilities are separated only through the Weibull form and the shape
   of the distribution of the check index, so the covariance of a free table of
   two probabilities is wide.
4. **The likelihood-ratio test has a boundary null.** The constant probability
   is the fading model at `rho = 1`. The p-value is the classical
   `P(chi2_1 > stat) / 2`. The search for `rho` stops at 0.99909 (the logit
   within 7), so the statistic is floored at zero; the level was measured by a
   seeded study and is not assumed.
5. **Limits.** At most 20000 checks before an age (or before the horizon of an
   infinite age), tables of at most 1500 values, at most 1500 checks per
   history and at most 20 free probabilities in a fit (the second differences
   cost of the order of the square of the number of parameters); the search
   for the optimal age uses at most 1500 checks. An infinite age needs a held
   probability of at least 1e-12 (a smaller one overflows the expected time to
   find a failure and is refused).
6. **Convergence.** The Newton iteration stops when the free gradient is below
   `max(1e-4, 1e-9 (1 + |loglik|))`: central differences of step 1e-6 have a
   noise floor of about `2e-10 |loglik|`, which exceeded a fixed 1e-4 at a
   million items.

## Consequences

- A falling detection probability makes the cycle longer in undetected time than
  the constant probability of its first value; the policy is not the constant
  one with the mean detection of the cycle.
- The cost rate has a kink at every multiple of the check interval, so the
  minimum can sit at a check; a second local minimum between grid points is
  not excluded.
- The estimator is asymptotic and needs many items and many checks per item:
  with 600 items and 16 to 24 checks the three parameters of a constant
  probability are determined, but when the detection delay is short against
  the spread of the lifetime the probability runs to the boundary in a visible
  share of records: with seeds 1000 to 1059, 600 items, tau = 0.5, scale 4,
  shape 2.5, p = 0.5 and 14, 18 or 22 checks, 10 of 60 records end at the
  boundary (a mean delay of one check, 0.5, against a lifetime scale of 4; not
  a test). A free table of two probabilities has standard errors of 0.16 and
  0.63 (1500 items, seed 0, table (0.2, 0.5)).
- In the study of the tests the ratio of the empirical SD to the
  root-mean-square standard error is 1.008, 0.877 and 0.811 for the scale, the
  shape and the probability. With 40 records the ratio has a relative standard
  error of about 0.11, so these are consistent with 1 and no direction of bias
  of the standard errors is established.
- Part A is for a stated parametric family or a stated table. A nonparametric
  count dependence, a dependence on covariates, a detection probability that
  depends on both the count and the time since the failure, subspace or
  semiparametric estimation of the lifetime, and the uncertainty of the fitted
  parameters in the optimal age are not provided.

## Verification evidence

`tests/test_measurement_oot_check_count_detection.py` (no roadmap fixture;
oracles recomputed in the tests; 34 tests, 17.7 s under pytest on Python 3.12
including the package import):

- Constant table: for tables of one value or of four equal values, `p` = 0.3,
  0.7 and 1, shapes 0.7, 1.7 and 3, ages 0.9, 2.3, 5.5 and (for `p < 1`)
  infinity, interval 0.25 and scale 1.5, every field of the cycle and the cost
  rate equal those of `imperfect_checked_cycle` and
  `imperfect_checked_cost_rate` (relative differences at most 1.2e-15; the
  cases are those of the test `test_cycle_and_cost_rate_equal_imperfect_policy`,
  which asserts 1e-10). The optimal age 0.689024 and the rate
  2.802843 for the constant 0.6 equal those of `optimal_imperfect_checked_age`
  (3.7e-9 in the age, none in the rate).
- Double sum: for three tables (0.2, 0.5, 0.8, 0.4), (0.9, 0.5, 0.3, 0.1) and
  (0.15, 0.35, 0.6, 0.85, 0.95), interval 0.35, scale 1.6 and four pairs of
  shape and age, the operating length equals a double sum over the failure cell
  and the count at relative difference 1.7e-16 and the detection probability at
  2.2e-16; for an infinite age the three tables agree with a sum over 700
  counts at 2.2e-15. For the first table at the age 1.7 (shape 1.8) `L` =
  1.513581, `P_d` = 0.325220 and `E[U]` = 0.311037 (Simpson's rule, difference
  1.2e-12). The falling table `0.8 * 0.5^(n-1)` has `P_d` = 0.675994 against
  0.728858 for the constant 0.8.
- Optimal age: for the tables (0.2, 0.5, 0.8, 0.9) and (0.9, 0.5, 0.3, 0.2)
  the optimal ages 0.696444 and 0.683703 with rates 2.793972 and 2.809141 are
  not above an exhaustive scan (2.794001 and 2.809174; differences 3.0e-5 and
  3.4e-5). A cap on the age is reported.
- Simulation: renewal simulations of 40000 cycles (seeds 11, 12 and 13) are
  0.79, 0.03 and 0.31 standard errors from the exact cost rate (3.188625,
  2.929794 and 3.564182).
- Likelihood: for the table (0.3, 0.6, 0.9), interval 1, scale 2.2, shape 1.7
  and 11 histories the log-likelihood -18.30961 equals the brute-force sum
  (double sum over the failure cell and the detection index); the one-value
  and three-equal-values tables agree at 2.0e-16; the outcomes of 1, 3 and 6
  checks sum to one within 1e-13; simulated frequencies of 20000 histories
  are within 1.97 standard errors. With one check per item two parameter sets
  that keep `F(tau) p_1` have the same likelihood within 1e-12 and the fit
  refuses them; no find, too few checks and too few finds (a minimum-sample
  rule) are refused, as are more than 20 free probabilities and a held
  probability below 1e-12 at an infinite age.
- Fit: in 40 seeded records of 600 items (interval 0.5, scale 4, shape 2.5,
  probability 0.3, 16, 20 or 24 checks) every estimate is within 4 reported
  standard errors (40 of 40 for each, largest |z| 2.70, 1.68 and 2.46); the
  empirical SDs 0.2711, 0.1324 and 0.04725 are 1.008, 0.877 and 0.811 of the
  root-mean-square standard errors (asserted within 1 plus or minus
  `3 / sqrt(2 R)`); no point of a grid of 75 neighbours beats the fit; the
  covariance times minus the Hessian of step 1e-3 is the identity within 2e-3. The largest score of the 40 fits is 9.4e-6.
  A fading fit of 4000 items recovers all four parameters within 4 standard
  errors (3.909, 2.491, 0.543 and 0.839 for 4, 2.5, 0.6 and 0.8). Perfect
  detection gives `p` at the boundary with no covariance. All finds at check 4
  with 70 replacements after 10 checks (the supremum is at an infinite shape)
  and a lifetime of shape 60 (seeds 1 and 2, 400 items) are reported at the
  boundary with no covariance; the first has the log-likelihood -114.696, at
  the analytic supremum (-125.23 before the shape start was added, reported as
  an interior fit). A million items at the expected counts converge, with the
  gradient tolerance scaled, to the truth within 2e-4.
- Likelihood-ratio test: the p-value equals `1 - Phi(sqrt(stat))` from the
  normal law (1e-12). Under a constant probability 0.3 (interval 1, scale 3.5,
  shape 2.5, 300 items of 9, 10 or 11 checks) it rejects at 0.05 in 3 of 50
  seeded records (0.06, Monte Carlo standard error 0.031, asserted within three
  of them of 0.05) with a mean statistic 0.578 (0.5 for the mixture law,
  asserted within four standard errors); under `p_n = 0.3 * 0.8^(n-1)` it
  rejects in 10 of 10 records (asserted at least 8). The level check is weak
  evidence: 50 records cannot detect a level below about 0.14, so a
  conservative test passes it. Seeds 5000 to 5199 of the same configuration
  (including the 50 test seeds; not a test, it takes about 25 s) give 10
  rejections (0.050, Monte Carlo standard error 0.015), 107 statistics at zero
  and a mean statistic 0.499; the test also asserts that the share of positive
  statistics is within four binomial standard errors of one half.
