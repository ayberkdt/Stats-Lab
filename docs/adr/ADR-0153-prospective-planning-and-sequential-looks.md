# ADR-0153: Prospective planning, precision floors and group-sequential looks

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

`uncertis.stats.inference.testing.power` covered z and t tests for means. Work package 08
of the measurement roadmap asks for planning before the data: exact power
for linear models, precision targets with shared errors, clustered data,
equivalence, sequential looks, and sample-size formulas whose
approximations are checked against exact power. It also asks that observed
("post hoc") power not be offered as evidence.

## Decision

1. **New module `measurement.design.power.sample_size` (layer 5)**, reusing the distributions
   and `stats.inference.t_test_power`:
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

## Amendment: alpha spending, simulated power, cost curves and the planning report

Date: 2026-12-02

### Decision

- `measurement.design.power.spending_cost.alpha_spending_boundaries` solves two-sided
  boundaries so that every look spends its share of an alpha-spending
  function (O'Brien-Fleming-type `2 - 2 Phi(z / sqrt(t))`, Pocock-type
  `alpha ln(1 + (e - 1) t)`, or a user callable) for arbitrary information
  fractions. Each boundary is the root of the first-crossing probability of
  the recursion of EQ-MEAS-PLAN-005; the result carries the target and the
  recomputed cumulative alpha at every look (EQ-MEAS-PLAN-008).
- Power of a balanced two-arm cluster design (t test on cluster means) and of
  the random-intercept F test is known exactly (EQ-MEAS-PLAN-009). The
  simulations (`simulate_cluster_treatment_power`,
  `simulate_variance_component_power`) generate unit-level data, analyse it,
  and report the estimate with the binomial MCSE, a Wilson interval and fit
  failures counted separately (unconditional and conditional rates,
  EQ-MEAS-PLAN-010). Only balanced layouts are covered; unbalanced and
  likelihood-based mixed-model fits are not.
- Cost curves for a design with a cost per setup and a cost per run use the
  closed-form `m*` and minimum cost, an exhaustive integer search, and a
  frontier that marks targets at or below a shared-bias floor as infeasible
  (EQ-MEAS-PLAN-011).
- `measurement.design.power.report` records assumptions (value, unit, rationale),
  results with method, MCSE, replications and failures, derived warnings and
  the stop reason, and renders deterministic JSON and Markdown. It states
  that every quantity is prospective.

### Consequences

- Still open in work package 08: futility boundaries, confidence sequences
  tied to stopping rules, dropout and missingness scenarios, simulation for
  unbalanced or non-Gaussian mixed models, and the link to
  `ExperimentProtocol`.
- Boundaries cost about a second per design in pure Python (24 nodes per
  panel, 12 panels per look); they are meant for planning.
- The Lan-DeMets types are not the classical boundaries: for five equally
  spaced looks they differ in the second decimal, and the classical
  boundaries are recovered only by spending their own cumulative crossing
  probabilities.

### Verification evidence

`tests/test_design_spending_and_cost.py`:

- spent alpha equals the spending function at every look to 1e-9 for equal
  and unequal spacing, the total equals 0.05 to 1e-9, the first boundary
  equals `z_(1 - a(t_1)/2)`, doubling the quadrature panels changes the
  boundaries by less than 1e-6, and a seeded simulation of the five-look
  O'Brien-Fleming-type rule gives 0.05 within four MCSE;
- spending the cumulative crossing probabilities of the classical Pocock and
  O'Brien-Fleming boundaries (FX-08-GROUP-SEQ) returns those boundaries to
  1e-6 at four panels per look;
- cluster power equals the noncentral-t power at the cluster-mean effect size
  and the F tail at the scaled critical value; seeded simulations agree
  within four MCSE, the null rates are near 0.05, and degenerate scales are
  counted as failures;
- the cost optimum equals `sqrt(c_s sigma_w^2 / (c_r sigma_b^2))` and
  `(sigma_b sqrt(c_s) + sigma_w sqrt(c_r))^2 / V`, the integer design equals
  an exhaustive search over `a < 800`, `m < 80`, and targets at or below the
  shared bias are infeasible;
- the report round-trips through JSON, repeats exactly, and warns about fit
  failures and an MCSE above its tolerance.

References: [REF-LAN-DEMETS-1983], [REF-POCOCK-1977],
[REF-OBRIEN-FLEMING-1979], [REF-HOENIG-HEISEY-2001].
