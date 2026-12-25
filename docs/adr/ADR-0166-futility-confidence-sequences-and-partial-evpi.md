# ADR-0166: Futility boundaries, confidence sequences, dropout power and regression partial EVPI

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 08 of the measurement roadmap asks for sequential planning
beyond efficacy-only alpha spending: stopping for futility, a sequential
interval that is valid at every sample size, and power that accounts for
units lost before analysis. Work package 14 asks for value-of-information
estimators that avoid the inner loop (regression-based partial EVPI), a
study of the bias of nested Monte Carlo EVSI, and a decision that includes
a retest at a cost next to accept and reject. The library already has
alpha-spending boundaries by recursive integration (`measurement.design.power.spending_cost`),
balanced ANOVA and cluster power, and the normal and quadrature value of
information (`engineering.risk.decision.value_of_information`).

## Decision

1. **New module `measurement.design.sequential.futility` (layer 5)**, standard library only,
   reusing `measurement.design.power.sample_size._panel_nodes` and the spending functions of
   `measurement.design.power.spending_cost`:
   - `futility_boundaries`: efficacy boundaries from an alpha-spending
     function and futility boundaries from a beta-spending function,
     one-sided (`Z >= b`, `Z <= a`) or two-sided (`|Z| >= b`, inner wedge
     `|Z| <= a`), binding or non-binding, with the drift solved for the
     requested power. The power, the type I error with and without obeying
     futility and the expected information come from the same recursive
     Gauss-Legendre integration, started from a point mass at information
     zero. `group_sequential_operating_characteristics` evaluates any given
     boundaries [EQ-MEAS-PLAN-012];
   - `normal_mixture_confidence_sequence`, `normal_mixture_radius`,
     `tune_prior_count`, `confidence_sequence_horizon_miscoverage` (exact,
     by the same recursion) and `simulate_confidence_sequence_coverage`
     (seeded, binomial MCSE). The mixing count must be declared before the
     data [EQ-MEAS-PLAN-013];
   - `anova_power_with_dropout` and `cluster_power_with_dropout`: exact
     enumeration of the binomial retention outcomes, with an unanalysable
     outcome counted as power zero, the plug-in power at the expected
     counts and the expected information [EQ-MEAS-PLAN-014].
2. **New module `engineering.risk.decision.partial_evpi` (layer 6)**:
   - `regression_partial_evpi`: orthonormal polynomial regression of each
     decision's net benefit on the parameter of interest, degree by
     leave-one-out PRESS (smallest within a tolerance of the best),
     bootstrap standard error with the degree fixed, and the sampling-only
     standard error reported separately [EQ-MEAS-VOI-007];
   - `nested_monte_carlo_evsi` (naive upward-biased estimator and a
     policy-evaluation estimator with an independent inner sample),
     `nested_evsi_expectation` (their expectations in closed form for a
     normal prior and linear accept value) and `nested_evsi_bias_study`
     [EQ-MEAS-VOI-008];
   - `three_action_decision`, `three_action_regions`, `ThreeActionSpec`:
     expected loss of accept, reject and retest against one specification
     limit, the retest information value and the optimal-action regions of
     the posterior mean [EQ-MEAS-VOI-009].
3. **Nothing is clipped.** A negative regression partial EVPI raises an
   error; the simulation functions return their standard errors; a futility
   boundary that reaches its efficacy boundary is capped and reported in
   `warnings`.
4. **New references** `REF-STRONG-OAKLEY-BRENNAN-2014` and
   `REF-RAINFORTH-2018`, both marked as not read; the mathematics is
   derived in the equation records. (The second is the same paper as
   `REF-RAINFORTH-ETAL-2018`; ADR-0672 keeps only that key.)

## Consequences

- With `sides = 2` and no futility look the efficacy boundaries are those
  of `alpha_spending_boundaries`; the constant Pocock and O'Brien-Fleming
  boundaries of the fixture are reproduced through the spending function
  they imply, not as shapes: a binding design with a boundary shape
  (a constant solved jointly with futility) is not offered.
- The two-sided futility region is an inner wedge, which is a design choice
  of this module and not the only one. Futility is on the Z scale of the
  planned information; a change of the information fractions after the first
  look is not handled.
- The confidence sequence needs a known variance (or a sub-Gaussian scale);
  an unknown variance, the empirical-Bernstein and betting sequences and
  e-processes are open in work package 08.
- Dropout is independent of the outcome and removes whole observations
  (ANOVA) or clusters; informative dropout, replicate-level dropout inside
  clusters and the mixed-model boundary failures remain open.
- The regression estimator uses a polynomial basis in one parameter; the
  multi-parameter and spline or Gaussian-process smoothers, the two-level
  EVSI by regression, and the moment-matching and importance-sampling
  inner approximations remain open in work package 14. The three-action
  decision covers one normal measurand with one limit; two-sided limits,
  vector requirements and heteroscedastic retests are open.

## Verification evidence

`tests/test_design_sequential_ext.py` and
`tests/test_risk_value_of_information_ext.py`, with fixture IDs in the test
names:

- FX-08-GROUP-SEQ: with no futility look the boundaries equal
  `alpha_spending_boundaries` to 2.1e-12; the Pocock constant 2.413176 and
  the O'Brien-Fleming boundaries 4.561742, 3.225639, 2.633723, 2.280871,
  2.040073 (stored 2.41318 and 4.56174, 3.22564, 2.63372, 2.28087, 2.04007)
  are recovered through their implied spending to 1e-8; naive peeking at
  1.96 has type I error 0.141679 (stored 0.1417).
- Futility, five equal looks, power 0.9, panels 4: one-sided non-binding at
  alpha 0.025 gives efficacy 4.87688, 3.35701, 2.68028, 2.28982, 2.03103,
  futility -1.97725, -0.20704, 0.76442, 1.44675, drift 3.39875, power
  0.9 (error 5e-15), type I error 0.022422 obeyed and 0.025 ignored,
  inflation 1.0994, expected information 0.5652 (null) and 0.7031
  (alternative); the first-look boundaries match the normal quantiles to
  1e-10; binding gives drift 3.34261, final boundary 1.96577, type I error
  0.025 obeyed and 0.028039 ignored, inflation 1.0633. A simulation of
  40000 score paths per hypothesis agrees within four standard errors.
- Confidence sequence: radius from the formula at 1e-12; the tuned count at
  `n_0 = 30`, `alpha = 0.05` is 3.65320; exact miscoverage up to 30 is
  0.012177 (panels 4 and 6 agree to 1e-9), the seeded simulation of 20000
  sequences gives 0.01145 with MCSE 0.00075, and a fixed 1.96 reading at
  every look has 0.280.
- Dropout: no dropout reproduces FX-08-ANOVA-POWER (0.457992, noncentrality
  5) and `cluster_treatment_power`; at rate 0.2 the ANOVA expected power is
  0.362764 (plug-in 0.365939, simulation 0.3614, MCSE 0.0034) with
  expected information 0.7931, and the cluster design 0.672876 (plug-in
  0.683044, planned 0.790640); two hand-enumerated cases agree at 1e-12.
- FX-14-EVPI-EVSI: exact EVSI 0.1974780654 and EVPI 0.2667612421 by the
  closed form; one inner draw makes the naive expectation equal the EVPI;
  the expected bias of the naive and policy estimators at M = 4 is
  +0.018541 and -0.017612, and times M approaches
  `s^2 phi(mu/tau) / (2 tau)` to 1e-4 at M = 1e6. The bias study (outer 2000,
  6 runs, seed 11) gives z-scores below 1.1 in absolute value at M = 1, 4
  and 16.
- Regression partial EVPI against the normal closed form 0.266761: 0.289398
  with bootstrap standard error 0.018532 (degree 1, 1500 draws); a cubic
  conditional mean has exact value 0.578299 by Simpson quadrature, the
  selected degree 3 gives 0.536261 (standard error 0.050707) and degree 1
  gives 0.832005.
- Three actions: FX-14-SPECIFIC-RISK probability 0.158655 for mean 505,
  standard deviation 5, lower limit 500; a perfect retest at cost 0.05 with
  losses 10 and 2 has retest region (9.227251, 10.587989) for posterior
  standard deviation 0.3, equal to the closed-form normal quantiles at 1e-9;
  a finite retest (variance 0.1) has (9.415796, 10.111560), whose boundaries
  equalize the losses to 1e-7 against an independent Simpson quadrature; a
  retest dearer than `k_a k_r / (k_a + k_r)` leaves only the switch point
  9.709774.
