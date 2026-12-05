# ADR-0184: Joint measurement-and-calibration design and dynamic observability

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 18 of the measurement roadmap lists research directions. R-A asks
when buying calibration, or marginalizing the nuisance, changes the preferred
experiment; R-B asks for the Fisher information of a linear Gaussian
state-space model with a shared nuisance and for the effect of a finite sensor
bandwidth on identifiability. The roadmap's novelty protocol forbids claiming
novelty without an extensive literature search, and no such search was done
for this change. The exactly solvable linear-Gaussian parts need no new
machinery: the design layer already has the saturation of repeats under a
shared offset, the gain with calibration readings and an exhaustive allocation
search, and the measurement layer has the profile-likelihood classification.

## Decision

1. **New module `measurement.design.metrology.joint_calibration` (layer 5)**, standard library
   only, reusing `measurement.design.metrology.gain`, `measurement.design.metrology.budgeted_sequential`
   (Schur complement) and `numerics.linalg`:
   - R-A: `SharedNuisanceModel` (offset or gain, with loadings),
     `design_information`, `repeats_for_information_fraction`
     [EQ-MEAS-DES-018]; `compare_marginal_purchase` and `optimal_budget_split`
     with the critical budget and the integer optimum [EQ-MEAS-DES-019];
     `normal_preposterior_evsi`, `evaluate_design_value` and
     `optimal_net_value_design` [EQ-MEAS-DES-020].
   - R-B: `LinearStateSpaceModel`, `state_space_fisher_information` and
     `state_space_negative_log_likelihood` [EQ-MEAS-DES-021];
     `with_first_order_sensor`, `sampling_loss` and `best_sampling_times`
     [EQ-MEAS-DES-022]; `lagged_modal_information` and
     `lagged_modal_information_spectral` [EQ-MEAS-DES-023].
2. **Derived here, checked numerically.** The roadmap gives no general
   conditions. The crossover rule, the critical budget, the Lagrange split, the
   stacked covariance with process noise, the lag as an augmented state and
   the modal information sums are derived in the EQ text and checked against a
   stacked joint covariance, an exhaustive search, a fine scan of the budget
   line, finite differences, a quadrature, a seeded simulation and an
   independent determinant formula.
3. **The risk module is not imported.** `engineering.risk` is in a higher layer, so the
   normal EVSI closed form is written again in the design layer and the test
   compares it with `engineering.risk.normal_value_of_information`.
4. **No novelty claim.** Nothing here is asserted to be new. A combination of
   known linear-Gaussian results is software, not an algorithm.

## Consequences

- Not started: nonlinear, heteroscedastic, quantized and dynamic extensions of
  R-A; a goal quantity other than `theta` itself for the split (the posterior
  variance of `theta` is reported, not a general contrast); parameters that
  enter the transition or the covariance (the general Gaussian Fisher function
  covers their information but is not wired to the state-space stack);
  frequency-domain criteria for a finite horizon, colored noise or a stationary
  input; benchmarks of thermal, IMU and modal systems with held-out
  trajectories, decision loss and estimator bias; R-C, R-D beyond ADR-0163 and
  R-E.
- The continuous split is a relaxation of an integer problem; the function
  returns the integer optimum for purchases.
- The exhaustive sampling search is limited to 20000 subsets.

## Verification evidence

`tests/test_design_measurement_research.py`, with fixture IDs in the test
names:

- FX-12-EIG-SHARED-OFFSET: 0.649641, 0.952119 and 1.05648 nats for 1, 5 and 20
  repeats and the limit 1.09861, the gain equal to the joint log-determinant
  route to 1e-12, equal to `calibration_information_gain` with calibration
  readings, and with a gain loading checked against the stacked covariance.
- FX-14-CAL-VS-REPEATS: effective variances 0.6 and 0.545455, EVSI 0.187831 and
  0.192972, net values 0.167831 and 0.178972 within half a unit of the stored
  digit; the same values from `engineering.risk.normal_value_of_information`, a Simpson
  quadrature and a seeded simulation of the joint model within four standard
  errors; the net-value grid search picks a design with calibration (9 repeats
  and 1 calibration, net 0.212099).
- Crossover: with the FX-14 inputs the second repeat is the last worth buying
  (crossover 1.06525 repeats); the preferred purchase agrees with the
  brute-force fall of the effective variance per cost on 45 cases.
- Optimal split: the continuous optimum equals a 200000-point scan of the
  budget line; the integer optimum equals the exhaustive search; a case where
  the standard design is optimal (critical budget 79.0569, budget 40 gives 40
  repeats and no calibration) and the same model at twice the critical budget
  (108 repeats and 10 calibrations, gain 0.0545 nats over the standard design).
- Stacked Fisher information: closed forms for a scalar plant (no offset,
  unknown constant, marginalized), the marginalized form tends to the Schur
  complement, equals the finite-difference Hessian of the negative
  log-likelihood (with process noise and the lag), the stacked covariance by
  hand and by a simulation of 120000 paths.
- Sensor lag: the augmented system reproduces the analytic lagged mode to
  1e-13; for plant modes 0.9 and -0.9, noise variance 0.25, lag 0.8 and 40
  samples both systems have observability rank 2, the Cramer-Rao variance of
  the fast mode rises from 0.0482 to 2.95 and the condition number from 1.93
  to 14.5; the profile-likelihood classification of the fast amplitude on a
  grid of width 4 is `identified` with the ideal sensor and
  `practically_nonidentifiable` with the lag, and the profile equals the
  Cramer-Rao parabola.
- Sampling design: the exhaustive D search over 495 schedules of 4 of 12
  samples equals the brute-force minimum of an independent determinant
  formula; the ideal-sensor schedule (0, 1, 10, 11) loses 1.32 in `-ln det`
  under the lagged sensor against the lag-aware schedule (0, 1, 4, 5).
- Frequency domain: the closed form of the modal information equals the
  Parseval integral to 1e-12 for six mode pairs and the direct sum, the
  stacked information converges to it, and the fast mode keeps 1.8 percent of
  its ideal-sensor information at lag 0.8.
