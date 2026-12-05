# ADR-0220: Non-linear and hierarchical drift, time to out-of-tolerance and a cost-based interval

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

Work package 15 of the measurement roadmap plans recalibration from an
inspection history. `measurement.traceability.multi_parent_chains.fit_linear_drift` and
`measurement.traceability.drift_models` cover a straight drift with interval-censored
entries. The roadmap names further model options (Brownian or linear drift,
survival, hierarchical models), asks that the censoring be modelled, and asks
to compare plans against the costs of calibration and out-of-tolerance use. It
gives no equations for them, and ILAC G24 (2007 text read, 2022 edition not
read) gives no cost rule.

## Decision

1. **New module `measurement.traceability.drift_nonlinear` (layer 5)**, standard library
   only, importing `stats.distributions`, `core` and `numerics.linalg`.
   - `fit_exponential_drift` fits `a + b (1 - exp(-k t))` by Gauss-Newton from
     the best fixed-rate straight fit on 61 log-spaced values of `k t_max`,
     with step halving, `s^2 (J' J)^-1` as covariance, and delta-method
     intervals of the curve and of a new reading with the `t` quantile
     `n - 3` [EQ-MEAS-TRC-020]. A history that does not identify the rate is
     refused.
   - `fit_hierarchical_drift` fits a line per instrument with intercept and
     slope drawn from `N(beta, G)`: pooled within-instrument variance, the
     unbiased moment estimate of `G` projected onto the positive semidefinite
     matrices (`truncated` reports it), the generalized least-squares type
     line from the weights `(G + S_i)^-1`, shrunk lines and their error
     covariances, and predictive standard deviations for a fitted and for a
     new instrument [EQ-MEAS-TRC-021]. REML is not implemented.
2. **New module `measurement.traceability.oot_survival` (layer 5)**, standard library
   only.
   - `fit_weibull_oot` is the maximum-likelihood Weibull fit of the time to
     out-of-tolerance with right-censored records, through the profile score
     of the shape (unique root) with the closed-form information in
     `(log eta, log beta)`; `fit_exponential_oot` is the shape-one closed form
     [EQ-MEAS-TRC-022].
   - `weibull_interval` solves `S(T) = target` and optionally returns the
     lower one-sided delta-method limit, capped at the policy maximum
     [EQ-MEAS-TRC-023].
   - `cost_optimal_interval` and `weibull_cost_rate` implement the stated
     renewal-reward cost model `C(T) = (c_cal + c_oot E[(T - X)^+]) / T`; the
     minimizer solves `E[X; X <= T] = c_cal / c_oot`, a gamma quantile, with
     `C(T*) = c_oot F(T*)`, and the absence of a finite minimizer is reported
     [EQ-MEAS-TRC-024].
3. **The cost model is an assumption, not a finding.** Calibrations restore
   the as-adjusted state, an out-of-tolerance state is discovered only at a
   calibration, and the two costs are inputs a person sets. Results are
   recommendations for review and never exceed a policy maximum.

## Consequences

- Event times are the as-found check times, taken as exact. Interval
  censoring between checks, Brownian drift, adjustment and preventive
  replacement as events, covariates, downtime and failure-consequence costs,
  and a comparison of fixed-calendar, usage-based and cost-based plans on
  one history remain open in work package 15.
- The intervals of the exponential curve and the confidence limit of the
  Weibull interval are asymptotic; the latter covered 0.922 at a nominal
  0.95 with 250 records. The hierarchical predictive intervals treat the
  variance components as known and covered 0.935 at a nominal 0.95 with ten
  instruments.
- ILAC G24:2022 was not read, and no source is cited for the model equations;
  they are derived here and checked by independent routes.

## Verification evidence

`tests/test_measurement_drift_survival.py` (32 tests). The roadmap catalogue
has no fixture for these models, so no test carries an `FX-` identifier.

- Exponential approach: a noise-free curve `(0.02, 0.35, 0.25)` on 24 times is
  recovered to 1e-15 relative in 4 iterations with residual sum of squares
  2.6e-32; the gradient equals a central difference to 1e-7; the covariance
  equals `s^2 (J' J)^-1` from a dense inverse to 1e-9; the noisy fit has a
  vanishing numerical score and no tested neighbour is lower; 1000 seeded
  histories (`sigma = 0.02`): the 95 % interval of the curve at `t = 12`
  covered 0.952 (Monte Carlo standard error 0.0068) and of a new reading
  0.957 (0.0064). Too few readings, repeated times, flat data, negative time
  and an invalid level are refused.
- Hierarchical drift: with supplied `sigma^2` and `G` the fixed effects, their
  covariance, the shrunk lines and their error covariances equal the dense
  Henderson mixed-model solution, largest relative difference 1.2e-13; with
  estimated components (three seeds, 9 instruments) they equal the dense
  marginal `V` solution to 1e-10; with one common design the type line is the
  mean of the own lines at 1e-12; `G = 0` gives the pooled least-squares line
  at 1e-12 and a huge `G` the own lines at 1e-6; an indefinite moment
  estimate (raw slope variance `-2 c^2 / 5` to 1e-12) is projected to the
  nearest semidefinite matrix (no one of 4000 random semidefinite matrices is
  closer); 800 seeded sets of 10 instruments: means of `sigma^2`, `G_aa`,
  `G_ab`, `G_bb` 0.0015933, 0.0025657, 0.00027093, 0.00039692 against 0.0016,
  0.0025, 0.0003, 0.0004 (largest standardized difference 1.88), shrinkage
  gain in squared error 0.001876 (9.7 standard errors), interval coverage of a
  future reading 0.935 (0.0028).
- Weibull: on 120 seeded records (66 events) the fit `eta = 2.15194`,
  `beta = 1.82854`, log-likelihood -114.251 is not exceeded by any point of a
  four-stage 41 by 41 grid, which lands within 2e-4 relative; the numerical
  score is below 1e-6 and the information matches second differences to 2e-5;
  the profile equations hold to 1e-12 and 1e-10; the exponential closed form
  and its likelihood agree with the Weibull likelihood at `beta = 1`; dropping
  the censored records gives `eta = 1.46055`. The interval has `S(T) = target`
  to 1e-12 for four targets, the confidence limit equals a numerical gradient
  of `log T` to 1e-8; 500 seeded sets of 250 records: the 95 % lower limit of
  `T_0.9` covered 0.922 (0.012) and the Wald interval of `log beta` 0.934
  (0.011). Too few events, all events at the largest time, an empty list, a
  zero time and invalid targets are refused.
- Cost: the incomplete-gamma cost rate equals Simpson quadrature of `F` to
  1e-8 for four parameter sets; the minimizers 1.37529, 8.00208, 0.683239 and
  9.43572 equal a 601-point grid with golden-section refinement to 1e-5; at
  the minimizer the cost rate equals `c_oot F(T*)` to 1e-11 (1.19785 for
  `(2, 1.8, 1, 3)`, `F(T*) = 0.399284`) and the slope is below 1e-8; the
  exponential equation holds to 1e-12 and equals bisection; with `c_cal`
  above `c_oot E[X]` the cost rate decreases and `finite_minimum` is false;
  the policy maximum binds; scaling both costs keeps the interval.

References: [REF-KLEIN-MOESCHBERGER-2003], [REF-LAIRD-WARE-1982],
[REF-HENDERSON-1975], [REF-GOLUB-VANLOAN-2013], [REF-ILAC-G24-2022],
[REF-ILAC-G24-OIML-D10-2007].
