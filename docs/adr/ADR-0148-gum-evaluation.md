# ADR-0148: GUM evaluation, vector and implicit propagation, second order

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

`uncertis.uq` already had an uncertainty budget, Monte Carlo propagation and
a comparison of the two. Work package 03 of the measurement roadmap asks for
the GUM itself as a checked toolkit: Type A and Type B evaluations, the
Welch-Satterthwaite degrees of freedom, a vector law of propagation with the
full output covariance, implicit models, the second-order terms the GUM gives
for nonlinear models, and joint statements about several outputs. Published
examples where first order fails (a stationary point, a mass calibration
whose first-order uncertainty is 30 % low) must be reproduced, not avoided.

## Decision

1. **New module `uq.gum.propagation` (layer 2)**, using `numerics` for forward-mode
   derivatives and `numerics.linalg` for QR solves:
   - `type_a_evaluation` (with the state-of-knowledge t value only for
     `n > 3`) and `type_b_standard_uncertainty` [EQ-MEAS-GUM-001];
   - `welch_satterthwaite` with fractional degrees of freedom
     [EQ-MEAS-GUM-002];
   - `propagate_gum` for vector models: covariance, correlation, Jacobian,
     signed contributions and cross terms, with the derivative method named
     (`"autodiff"`, `"symmetric"`, `"kragten"`) [EQ-MEAS-GUM-003];
   - `order=2`: the mean correction and the quadratic variance terms for a
     scalar output with uncorrelated normal inputs; the estimate and the
     variance are of the same order and correlated inputs are refused
     [EQ-MEAS-GUM-004];
   - `implicit_propagation`: Newton's method with QR solves; a failed solve
     returns an unresolved result with its residual, not an exception
     [EQ-MEAS-GUM-005];
   - `joint_box_coverage`, `joint_box_halfwidth`, `chi_square_radius` and
     `gaussian_quadratic_moments` [EQ-MEAS-GUM-006].
2. **Named `propagate_gum`**, not `propagate`, because
   `uncertis.uq.propagation.propagate` already exists with another contract.

## Consequences

- Third derivatives for the linear-cubic term are central differences of
  the exact Hessian, so the second-order terms carry a truncation error of
  that step; the published examples reproduce to their printed digits.
- Monte Carlo validation of the GUM result, adaptive Monte Carlo, the
  multivariate t of JCGM 102, coverage regions for non-Gaussian outputs,
  Bayesian Type A evaluation and the reporting of results with no moments
  remain open in work package 03, or are covered by the existing budget
  module.

## Verification evidence

`tests/test_uq_gum.py`, with fixture IDs in the test names:

- FX-03-TYPEB, FX-03-TYPEA-T (including `n = 3`), FX-03-WS and FX-03-JOINT
  against their closed forms and stored values.
- FX-03-KRAGTEN: exact 0.03375, one-sided 0.03374896221 (relative gap
  `-3.07e-05`), symmetric 0.0337500026.
- FX-03-GUM-H2: approach 1 with the observed input covariance and the
  zero-correlation variant, estimates, uncertainties and correlations.
- FX-03-SQUARE, FX-03-GUM5-EX16 (first order 0 at the origin, second order
  50/50, 150/111.8, 2550/502.49, exact moments 67.268, 120.52 and 504.5 for
  `r = 0.9`, a simulation check), FX-03-JCGM101-MASS (0.0538516, 0.0749635
  and the terms 0.05208 and 0.002604) and FX-03-GUM5-EX7 (0.05385, 0.07492).
- FX-03-IMPLICIT and FX-05-GUM5-EX13: ten temperatures, their uncertainties
  and all 45 correlations, and the single temperature of JCGM 102 9.5.2.

References: [REF-JCGM-100-2008], [REF-JCGM-101-2008], [REF-JCGM-102-2011],
[REF-JCGM-GUM-5-2026], [REF-KRAGTEN-1994].

## Amendment: worked examples and Monte Carlo validation

Status: accepted, 2026-12-02. This amendment extends the decision above; it
changes none of it.

### Context

The published examples of the GUM, JCGM 101, JCGM 102, GUM-5 and NIST TN 1900
test the law of propagation where it is weakest: strong nonlinearity, inputs
with heavy tails, outputs with no moments, correlated or repeated inputs,
complex quantities and singular covariances. The first decision covers the
closed-form budgets only.

### Decision

- `uncertis.uq.gum.monte_carlo` holds the Monte Carlo side: input laws
  (arcsine, curvilinear trapezoid, a t law rescaled to a stated standard
  deviation), vector propagation with exact accounting of rejected and failed
  draws, highest-density regions, joint coverage factors, the Gaussian
  summary check, the exact distribution of a sum of rectangles, Rice moments,
  the comparison of intervals of JCGM 101 clause 8 and the signed-rank
  interval ([EQ-MEAS-GUM-007] to [EQ-MEAS-GUM-012], [EQ-MEAS-GUM-015],
  [EQ-MEAS-GUM-019]).
- `uncertis.uq.gum.propagation` gains the correlated Welch-Satterthwaite formula, the
  vector Type A evaluation with its multivariate t law, matrix definiteness,
  the linearization table, the repeated-input flag and polar complex
  arithmetic ([EQ-MEAS-GUM-013], [EQ-MEAS-GUM-014], [EQ-MEAS-GUM-016] to
  [EQ-MEAS-GUM-018]).
- When an input t law has two or fewer degrees of freedom the mean, standard
  deviation and covariance of the output are not reported; the median and the
  coverage intervals are, with a note. Draws rejected by a stated domain and
  draws on which the model fails are counted, and
  `retained + rejected_by_domain + failures = draws` always holds.
- Definiteness is decided from the eigenvalues of the numbers held with a
  relative tolerance `1e-10 |lambda_max|`; a singular output covariance is
  reported as singular and is never repaired.
- Monte Carlo results are independent checks only. A test compares them with
  a stored value within four standard errors of the run (and of the stored
  run where one is given); the standard error of an interval endpoint comes
  from batch scatter.

### Consequences

- Values printed in a source that the equations do not reproduce are not used
  as expected values. They are tested as "does not reproduce" or "reproduces
  only with ...": the viscometer statement of 1.11 (E3), the factor 2 of the
  pitot equation (E4), the angle units of E26, the 0.7 mL of E9, the water
  fraction and CO2 uncertainty of GUM-5 Example 4, the side named in the
  clause of Example 14, the equation reference of Example 5 and the note of
  the JCGM 102 impedance example.
- The correlated Welch-Satterthwaite formula and the formula that divides by
  `sum T_i^2 / nu_i` with the covariance in the numerator (Example 2, 5.205)
  differ; the library implements the first and the test computes the second.
- Adaptive Monte Carlo and Bayesian Type A evaluation are unchanged.

### Verification evidence

`tests/test_uq_gum_examples.py`, with fixture IDs in the test names:

- FX-03-TN1900-E2: mean 25.59090909, `s` 4.092345828, `u` 0.8724910620,
  `k` 2.07961384, Student interval (23.776465, 27.405354); Walsh interval
  (23.625, 27.625), `C` = 65, achieved coverage 0.95384.
- FX-03-TN1900-E3: plug-in 5.687408197, first order 1.0269, Kragten 0.94,
  symmetric 1.04, second order 1.10; simulation mean, `u` and 95 % interval
  within four standard errors of the stored 5.8249, 1.1147, (4.0499, 8.3971).
- FX-03-GUM-H1: first order 31.66 (`u^2` 1002.2), second order 33.8, terms
  11.73 and 1.667, `nu_eff` 16.74.
- FX-03-JCGM101-GAUGE and FX-03-GUM5-EX8: Monte Carlo mean, `u` 35.8 and
  shortest 99 % interval from five replicates; first-order rows 31.699 (`nu`
  16.63), 32.019 (15.78), 33.635; second-order 35.669 and 35.677.
- FX-03-JCGM101-TOL: tolerances 5e-6, 5e-5 and 0.5; adaptive batch 10000 for
  `p` 0.95 and 0.99.
- FX-03-JCGM102-POLAR: first-order `(x1, 0, 0.01, 0.01/x1, rho)`; Rice moments
  (0.012564, 0.0065677), (0.015486, 0.0077584), (0.100501, 0.0099747); the
  Gaussian summary invalid at `x1 = 0.001`, valid at 0.1; the angle density at
  `x1 = 0.001`, `r = 0.9` has two components.
- FX-03-GUM5-EX6: half-widths 3.91993, 3.87941 (closed form
  `2 sqrt(3) (2 - (3/5)^(1/4))`), distance 0.04052 against 0.05, and 19.891
  against 17.016 (not validated).
- FX-03-GUM5-EX3: 180.1557, `u` 0.00381 from 7.79e-05, 0.000577, 0.000214.
- FX-03-GUM5-EX14: the seven rows of the table, sensitivity 0.0188983, `u`
  0.05411, largest difference 0.01123 at `k = -3`.
- FX-03-GUM5-EX15: `u` 9.912, `nu_eff` 184750 (stored 184800 within 50), 19.43;
  simulation `u` against the analytic 10.141.
- FX-03-GUM5-EX4: eight amount fractions and uncertainties to their stored
  digits, `r(Ar, N2)` -0.5516, singular covariance (eigenvalue ratio below
  1e-12).
- FX-03-GUM5-EX2: estimate 0.0140283, `u` 0.00202, `nu_eff` 4.809 with the
  correlated formula (5.205 only with the formula above), `U` 0.005254; the
  simulation retains 93 %, withholds mean and `u` and has batch standard
  deviations that differ by more than a factor of three.
- FX-03-GUM5-EX5: `u_ind` 835.16169, `u_cor` 835.16171, repeated pairs
  (1, 2) and (4, 5).
- FX-03-GUM-H4: `r` 0.646, ratio 3.16661, 1.42 % and 2.09 %, mean ratio
  3.17019, 1.44 %.
- FX-03-TN1900-E11: 30.04025, `u` 0.009132; simulation coverage of `+-u`
  0.61, of `+-2u` 0.985, two intervals in the 68 % region that excludes the
  mean.
- FX-03-TN1900-E4: 40.6448, `u` 0.2461, relative 0.006054; the factor 2 gives
  57.4804 with the same relative uncertainty.
- FX-03-TN1900-E26: 1.5172869, `u` 1.68e-06; literal t inputs give 1.84e-06.
- FX-03-TN1900-E13: 1.7266e-05, `u` 1.755e-06; the t3 inputs shorten the 95 %
  interval and lengthen the 99 % interval.
- FX-03-TN1900-E8-E9: exact interval (44.00804, 44.01076); E9 `u` 0.864 only
  with 0.07 mL.
- FX-03-TN1900-E15: estimate (0.0074478, 0.0030803), `u` (0.004989, 0.004486).
- FX-03-JCGM102-ADDITIVE: `kp` and `kq` by simulation near (2.45, 2.21),
  (2.38, 2.15), (2.28, 1.87); Bonferroni 2.2414, bivariate box 2.2121 at
  `r = 0.5`.
- FX-03-JCGM102-RX: `u` (0.05803, 0.2413, 0.193), correlations -0.5884 and
  -0.4853, t covariance factor 5, definiteness of the printed matrices
  (smallest eigenvalues 2.99e-05 and -0.000454).

References: [REF-JCGM-100-2008], [REF-JCGM-101-2008], [REF-JCGM-102-2011],
[REF-JCGM-GUM-5-2026], [REF-POSSOLO-2015], [REF-WILCOXON-1945],
[REF-RICE-1945].

## Amendment: Bayesian Type A evaluation

Status: accepted, 2026-12-02. This amendment replaces the sentence "Adaptive
Monte Carlo and Bayesian Type A evaluation are unchanged" of the preceding
amendment for the Bayesian part only; nothing else changes.

### Context

JCGM 101 clause 6.4.9 assigns a series of `n` indications a scaled and shifted
`t` law with `n - 1` degrees of freedom. Its standard deviation is
`sqrt((n - 1) / (n - 3))` times the GUM value `s / sqrt(n)` and does not exist
for `n <= 3`. `type_a_evaluation` reports both numbers but gives the user no
way to say what the prior was, to bring in prior knowledge or to see the
difference for a small series at a glance.

### Decision

- New module `uq.bayesian.type_a` (layer 2), standard library only.
- `reference_prior` and `bayesian_type_a` give the posterior of the mean under
  the reference prior `p(mu, sigma) ~ 1 / sigma`: `t` with `n - 1` degrees of
  freedom, location `xbar` and scale `s / sqrt(n)`. The result names its
  evaluation, carries the GUM `u` next to the posterior standard deviation
  and their ratio, and holds `None` for a standard deviation that does not
  exist. `bayesian_standard_uncertainty` raises `ValueError` instead
  [EQ-MEAS-GUM-020].
- `NormalInverseGamma`, `normal_inverse_gamma_prior`,
  `normal_inverse_gamma_update` and `mean_posterior` give the conjugate update
  for an informative prior (a weight in readings on the mean and degrees of
  freedom on the variance). The reference posterior is the limit
  `kappa = 0`, `alpha = -1/2`, `beta = 0`. An informative prior can give a
  finite variance for `n <= 3` [EQ-MEAS-GUM-021].
- `type_a_comparison_table` tabulates `u_GUM`, `u_Bayes`, their ratio, the
  interval half-width and the factor `k_B` that turns the posterior standard
  deviation into the interval, for small `n` [EQ-MEAS-GUM-022].
- `credible_interval` returns the equal-tail interval of the `t` posterior.
  Under the reference prior it is the same set as the GUM interval
  `xbar +- t u`; the two evaluations differ in the number called standard
  uncertainty, not in the interval.

### Consequences

- A result that combines a Bayesian Type A component with other components in
  the law of propagation uses the posterior standard deviation and must say
  so; the library does not mix the two silently.
- The prior `p(mu, sigma) ~ 1 / sigma` is one choice among reference priors;
  the multi-parameter Jeffreys prior in `(mu, sigma)` gives different degrees
  of freedom and is not offered. Priors other than normal-inverse-gamma,
  non-normal readings, Bayesian propagation through the model (a posterior of
  the output, not a standard deviation) and functional measurands remain open
  in work package 03.
- The roadmap mentions the frequentist and Bayesian readings of a Type A
  component (Kacker and Jones, Elster); this amendment implements only the
  `t` posterior of JCGM 101 and does not reproduce those papers, which were
  not read.

### Verification evidence

`tests/test_uq_gum_bayes.py`. Stored values are compared within half a unit of
their last digit; other numbers are formulas recomputed in the tests.

- FX-03-TYPEA-T: five readings, mean 10.006, `u_GUM` 0.01630950643,
  `u_t` 0.02306512519, ratio 1.414213562, 4 degrees of freedom; equal to
  `type_a_evaluation` to 1e-12; the 95 % credible interval equals
  `mean +- t u`; no variance for `n = 2, 3` (`None` and `ValueError`).
- The marginal density of the mean equals the integral of the joint law over
  `sigma` (ratios between three values of `mu`, relative 1e-8) for the
  reference prior and for an informative prior.
- Batch and sequential updates agree to 1e-12; the posterior `beta` equals the
  sum-of-squares decomposition to 1e-12; a 60000-draw seeded simulation agrees
  with the posterior mean, variance and 90 % interval within four standard
  errors.
- Table: `sqrt((n - 1) / (n - 3))` to 1e-12 (1.7321 at `n = 4`, 1.1339 at 10,
  1.0364 at 30); half-widths for `n = 2` (tangent) and `n = 3` (closed form of
  the `t` law with 2 degrees of freedom) to 1e-12.

References: [REF-JCGM-100-2008], [REF-JCGM-101-2008].
