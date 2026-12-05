# ADR-0271: Time-varying covariates and a cure fraction for interval-censored records, and age replacement with periodic checks

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0257 added covariates (an accelerated-failure-time model) and several
failure modes to the interval-censored Weibull time to out-of-tolerance, and
ADR-0249 added the cost rate and the optimal age of age replacement. Three
items were left open: a covariate that changes during the life of an
instrument (the operating temperature, the load class), a share of
instruments that never go out of tolerance, and a replacement policy for the
case where a failure is not seen when it happens but only at the next
periodic check.

No source was read for this change. The interval-censored likelihood, the
proportional-hazards form, the mixture-cure construction and the
renewal-reward theorem are standard and are labelled as not re-read; the
piecewise cumulative hazard, the scores through the accumulated hazards, the
cure likelihood and its scores, the expected cycle of the checked policy and
its cost rate are derived here and checked by independent routes in the tests.

## Decision

1. **A new module `measurement.traceability.oot_cure_checked` (layer 5)**, standard library
   only, that imports `measurement.traceability.oot_covariates_modes`,
   `measurement.traceability.oot_interval_brownian` and
   `measurement.traceability.oot_noisy_replacement` without changing them:
   - `CovariatePath`, `covariate_path_hazard`,
     `tv_cure_weibull_loglikelihood`, `tv_cure_weibull_scores`,
     `fit_tv_cure_weibull`, `TimeVaryingCureFit`: the Weibull model with
     proportional hazards on the cumulative hazard and a covariate that is
     constant between known change times, interval, exact and right-censored
     records, with an optional cure fraction that is constant or logistic in
     covariates [EQ-MEAS-TRC-060], [EQ-MEAS-TRC-061];
   - `CheckedReplacementCosts`, `checked_expected_cycle`, `CheckedCycle`,
     `checked_age_replacement_cost_rate`, `optimal_checked_age`,
     `OptimalCheckedAge`, `simulate_checked_age_replacement`: replacement at
     an age or at the first check after a failure, with a renewal cost, a
     failure cost and a cost per unit time of use out of tolerance before the
     failure is found [EQ-MEAS-TRC-062], [EQ-MEAS-TRC-063].
2. **The existing fits are the special cases.** A constant covariate gives the
   Weibull law of scale `eta exp(-z' gamma / beta)`, so the fit equals
   `fit_covariate_weibull` with `gamma_AFT = -gamma / beta`; with the
   coefficients held at zero and no cure fraction it equals
   `fit_interval_weibull`; a cure logit that tends to minus infinity is the
   model without cure; with `interval = 0` the cost rate is that of
   `age_replacement_cost_rate` without downtime.
3. **Cure fraction by a logit.** The cure probability is `expit(delta_0 + c'
   delta)`; the fit starts from a probability of 0.1. It is not constrained,
   so a data set with no cured instrument gives a logit that runs to a large
   negative value, a flag `converged = False` or a covariance of `None`.
4. **The cost rate of the checked policy is not smooth in the age.** Its
   derivative jumps up at every multiple of the interval, so the optimal age
   search compares the multiples of the interval in the bracket of the best
   grid point with a golden-section minimum and reports whether the optimum
   sits at a check (`at_check`).
5. **A policy with checks is a model of a perfect check.** A failure is found
   at the first check after it and not before; the cost of the time of use out
   of tolerance is a given rate, not estimated.

## Consequences

- The coefficients are log hazard ratios at every age. They are not log time
  ratios unless the covariate is constant in time, where `-gamma / beta` is
  the accelerated-failure-time coefficient.
- A cure fraction is only identified from instruments that were followed much
  longer than the susceptible ones fail. With short follow-up it is confounded
  with the scale. A fit that ignores a cure fraction of 0.3 overstates the
  scale by a factor `exp(0.61)` in the seeded study.
- With a positive cost of undetected use the cost rate of a checked policy can
  be lower than the classical one at the same age: the cycle is longer and the
  renewal cost is spread over it. The comparison is of two policies under
  different information, not of two measurements of one policy.
- The interval is refused beyond two million checks per age: use
  `interval = 0` for continuous checks.
- A covariate effect on the shape, shared frailty, dependent failure modes,
  a covariate that changes at unknown times, an imperfect check, downtime of
  the checked policy and a replacement at a check only (an age that is a
  multiple of the interval by construction) are not provided.

## Verification evidence

`tests/test_measurement_oot_cure_checked.py` (no roadmap fixture; oracles
recomputed in the tests; 25 tests, about 35 s on a loaded machine):

- Hazard and likelihood: the cumulative hazard equals a quadrature of the
  hazard over the segments (relative difference 5.0e-16 at three parameter sets
  and six times), an added change time with equal values changes it by 2.2e-16,
  and the likelihood of nine records of every kind on nine paths equals the one
  written from the quadrature survival (1.7e-16 relative). With a constant
  covariate it equals `interval_weibull_loglikelihood` at the rescaled scale
  (1.5e-16). The scores equal central differences to 1.1e-9 relative at three
  parameter sets, with and without a constant or logistic cure fraction.
- Fits: with constant covariates the fit equals `fit_covariate_weibull` (160
  records, `eta = 1.87460`, `beta = 1.63428`, log-likelihood -299.147,
  differences 0) with `gamma = -beta gamma_AFT`. With the coefficient held at
  zero it equals `fit_interval_weibull` (150 records, `eta = 1.85467`, `beta
  = 1.62963`, log-likelihood -300.744; differences 0, 1.4e-16 and 1.1e-13).
  The fit with a changing covariate (`eta = 1.99427`, `beta = 1.67583`,
  `gamma = 0.65294`, log-likelihood -279.662) is not exceeded by a grid or a
  Nelder-Mead maximization, has score 2.0e-14 and a covariance equal to the
  inverse of second differences. In 20 seeded sets of 150 instruments the
  errors of `log eta`, `gamma` and `log beta` have means 0.0096, 0.0139 and
  0.0208 (Monte Carlo standard errors 0.0125, 0.0268 and 0.0171) and the Wald
  interval of `gamma` covers in 0.95.
- Cure fraction: the likelihood equals the one written from the population
  survival (0 relative difference, constant and logistic), a logit of -10, -20
  and -40 differs from the model without cure by 1.2e-5, 5.3e-10 and 0. On 250
  seeded instruments (cure probability 0.3) the fit has cure probability
  0.33992 and log-likelihood -463.114 against -473.083 without cure, largest
  score 1.8e-14, not exceeded by a Nelder-Mead maximization. In 8 seeded sets
  the error of the cure probability has mean 0.0076 (standard error 0.0105),
  that of `log eta` -0.0228 (0.0182) and, ignoring the cure fraction, 0.6133
  (0.0203). A logistic cure probability on a binary covariate fits with
  largest score below 1e-7 and a larger cure probability for the covariate
  at one.
- Checked policy: the expected length and undetected time equal the quadrature
  of the density over each check interval at five parameter sets (1.9e-16 and
  9.0e-15 relative), the length for no age limit equals the direct sum to
  1e-10. With `interval = 0` the cost rate equals the classical one to 1e-12;
  with `T = 1.5` and `tau = T / 2^j` the difference halves with `tau` (-0.0589,
  -0.0151, -0.00380 and -0.000952 for `j = 4, 6, 8, 10`). Four seeded renewal
  simulations of 150000 cycles are within 0.75 standard errors of the formula.
  For `(eta, beta) = (2, 2.5)` and costs `(2, 10, 3)` the optimal age is
  0.913368 (`tau = 1`), 0.9 at a check (`tau = 0.1`) and 0.900166 (`tau = 0`),
  equal to `optimal_replacement_age` to 8e-9 relative; every optimum is not
  above an exhaustive scan of the age.
