# ADR-0153: Prospective planning, precision floors and group-sequential looks

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

`probstat.inference.power` covered z and t tests for means. Work package 08
of the measurement roadmap asks for planning before the data: exact power
for linear models, precision targets with shared errors, clustered data,
equivalence, sequential looks, and sample-size formulas whose
approximations are checked against exact power. It also asks that observed
("post hoc") power not be offered as evidence.

## Decision

1. **New module `design.planning` (layer 5)**, reusing the distributions
   and `inference.t_test_power`:
   - `anova_power` with the noncentral F survival function as a Poisson
     mixture of incomplete beta functions [EQ-MEAS-PLAN-001];
   - `shared_bias_sample_size`, which reports an infeasible target instead
     of returning a large `n` [EQ-MEAS-PLAN-002];
   - `design_effect` and `effective_sample_size` for equal equicorrelated
     clusters only [EQ-MEAS-PLAN-003];
   - `tost_power` as a joint probability [EQ-MEAS-PLAN-004];
   - `sequential_crossing_probability` and `group_sequential_boundaries`
     (Pocock, O'Brien-Fleming) by recursive composite Gauss-Legendre
     integration of the Brownian score process [EQ-MEAS-PLAN-005];
   - `shift_sample_size`, `proportion_sample_size` and
     `exact_binomial_power`: every approximate size carries the exact power
     at that size [EQ-MEAS-PLAN-006];
   - `normal_assurance` under a normal design prior [EQ-MEAS-PLAN-007].
2. **Planning only.** The module documentation states that power evaluated
   at an observed effect is a function of the p-value; no function accepts
   observed data.

## Consequences

- Alpha-spending functions (Lan-DeMets), futility boundaries, confidence
  sequences tied to stopping rules, simulation-based power for mixed
  models with fit failures, dropout models, cost curves and the planning
  report remain open in work package 08.
- The group-sequential solver costs a few seconds per design in pure
  Python; it is meant for planning, not for inner loops.

## Verification evidence

`tests/test_design_planning.py`, with fixture IDs in the test names:

- FX-08-ANOVA-POWER (and equal means giving `alpha`), FX-08-TOST-POWER
  (with a simulation within four standard errors), FX-08-SHARED-FLOOR and
  FX-08-DESIGN-EFFECT with its limits `rho = 0` and `rho = 1`.
- FX-08-GROUP-SEQ: the naive rate 0.1417, Pocock's 2.41318, the five
  O'Brien-Fleming boundaries, a quadrature-convergence check and a
  simulation of the naive and Pocock rates.
- FX-08-NIST-SAMPLESIZE: 8.5638, the t iteration `(9, 11, 11)` with exact
  power 0.9245, 101.22, 102 and 112 with exact binomial power, the
  non-monotone exact power path and the smallest size 109.
- Assurance equals the quadrature of the power over the prior.

References: [REF-NIST-SEMATECH-SAMPLE-SIZE], [REF-SCHUIRMANN-1987],
[REF-POCOCK-1977], [REF-OBRIEN-FLEMING-1979],
[REF-OHAGAN-STEVENS-CAMPBELL-2005], [REF-HOENIG-HEISEY-2001].
