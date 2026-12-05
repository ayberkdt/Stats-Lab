# ADR-0261: Sequentially rebalanced betting portfolio and power of unbalanced mixed-model designs

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

Work package 08 of the measurement roadmap covers planning and sequential
tools. Two gaps were open. The betting confidence sequences of Waudby-Smith
and Ramdas (arXiv:2010.09686v7) had every bet of Appendix B except the
sequentially rebalanced portfolio of Appendix B.8, the most general capital
process of the paper: the capital is split at every step among portions with
predictable weights and each portion is bet separately. Separately, the
simulated power of random-intercept designs in `measurement.design.power.spending_cost` was
limited to balanced layouts without loss of data, while measurement
campaigns have unequal numbers of runs per setup and lose runs to dropout
that depends on what was seen before.

## Decision

1. **New module `measurement.design.sequential.betting_rebalanced` (`uncertis.measurement.design`, layer 5,
   standard library only)** with equation (48) of Appendix B.8 as printed on
   pages 44 and 45 (read from the page images) [EQ-MEAS-PLAN-070]:
   - `srp_log_capital` for portions given by `BetSpec` strategies with fixed
     target weights and a `tilt` `eta` in the weights `theta_t^d` proportional
     to `theta_d (K_{t-1}^d)^eta`; `eta = 0` rebalances to the targets at
     every step and `eta = 1` never rebalances, which is the closed form
     `sum_d theta_d prod (1 + lambda^d (X - m))` printed before (48) (the
     tilt and the identification of the closed form are derived here);
   - `srp_grid_log_capital` for the constant-bet grid of gKelly;
   - `srp_log_capital_from_rule` for the general form in which a rule returns
     the weights and bets of every step from the past, with `D_t` free to
     vary, and the weights and the range of the bets are checked;
   - `srp_weights` (the predictable weights) and `srp_confidence_sequence`,
     the grid inversion of EQ-MEAS-PLAN-064 [EQ-MEAS-PLAN-071].
   Page 45 prints the range of the bets as `[1/(1 - m), 1/m]`; page 44 prints
   `[-1/(1 - m), 1/m]`, which is used. Sampling without replacement puts the
   conditional mean of equation (33) in place of `m` (Remark 4, derived here
   for SRP).
2. **New module `measurement.design.power.mixed_unbalanced`** for the treatment contrast
   of a two-arm design with a random intercept, unequal planned numbers of
   visits per cluster and a monotone dropout whose logit is
   `a + b y_j + c arm` (missing at random; `MarDropout`) [EQ-MEAS-PLAN-072,
   EQ-MEAS-PLAN-073]:
   - `unbalanced_contrast_variance` and `unbalanced_known_variance_power`:
     the generalized least squares variance of the arm coefficient and the
     exact power of the known-variance z test for a complete unbalanced
     design (derived here);
   - `simulate_unbalanced_mixed_power`: the simulated power with its binomial
     Monte Carlo standard error, Wilson interval and failure counts, the mean
     estimate of the contrast and the retained sample size, analysed by the
     existing `stats.inference.fit_linear_mixed_model` (REML, normal or
     Satterthwaite reference) or, with `analysis="known"`, by the GLS z test
     with the true variances.
3. **No change to existing modules.** `measurement.design.sequential.betting_variants` still says
   that the rebalanced portfolio is not implemented in its module docstring
   (line 44); that sentence is now out of date and is left for a later edit.

## Consequences

- Rebalancing is available for any of the bets of the library, and the paper's
  statement that SRP contains the other strategies is tested (one portion,
  dKelly, gKelly). Nothing claims that the set of an SRP confidence sequence
  is an interval; the hull of the grid points that pass is reported.
- The tilt is not in the paper; it is one predictable choice of weights, and any
  predictable choice keeps the capital a martingale (checked for `eta` 0, 0.5, 1
  and 2 and for a data-dependent rule).
- The simulated power of an unbalanced design with dropout has no closed form.
  The known-variance analysis is the exact reference of the machinery; the
  REML analysis estimates the variance components, so for small designs its
  power differs from the known-variance and cluster-mean values within Monte
  Carlo error (0.44 against 0.4902 for eight clusters of three visits).
- A fit that fails counts as a failure and as a non-rejection; the visit
  covariate is the planned index; the first visit is always observed. A
  non-monotone dropout, informative (not at random) dropout, unequal
  variances by arm, random slopes, binary or count outcomes and more than one
  contrast are not implemented.
- A REML fit takes about 20 ms for the designs of the tests, so power studies
  with Satterthwaite degrees of freedom are slow in pure Python.

## Verification evidence

`tests/test_design_betting_rebalanced.py` (no roadmap fixture):

- Equation (48) in exact fractions for dyadic bets and weights with `D_t` of 2,
  1 and 2, agreement to 1e-15; two steps by hand (factors 1 and 1 with
  rebalancing, 5/4 with capital-proportional weights).
- The recursion over the existing bets of LBOW, ONS-m (ascent) and aGRAPA and
  the closed form of page 44, both at relative 1e-12; one portion equal to the
  strategy alone, equal-weight no-rebalancing equal to dKelly and gKelly with
  and without replacement (largest difference 2.2e-16 and 1.1e-16 on a
  six-draw sample), all weight on one portion equal to that portion.
- Weights recomputed from the stand-alone capitals at 1e-12, unchanged when
  later draws change, and a rule that sees only the past.
- Expectation of the capital equal to one by enumeration of all 4^5 sequences
  of the law `P(0, 0.25, 0.6, 1) = (0.3, 0.2, 0.4, 0.1)` for `eta` 0, 0.5, 1 and
  2 (largest deviation 2.7e-15), of a rule with varying `D_t`, and of all 120
  orders of a five-point population (2.8e-15).
- Coverage: 0 and 1 misses over all 720 orders of a six-point population at
  alpha 0.2 (limit 144), 0 misses in 60 seeded samples at alpha 0.1 (MCSE
  0.0387).

`tests/test_design_mixed_power_unbalanced.py` (no roadmap fixture):

- The GLS variance against the dense inverse of the full covariance matrix
  (relative difference at most 2.1e-15, value 0.3729721 for the 14-cluster
  design); the balanced variance `2 (sigma_b^2 + sigma_w^2 / m) / a` at 1e-12;
  the exact z power 0.6901199 for effect 1.5 and size 0.05 at effect zero.
- The known-variance simulation, 2000 data sets, seed 1: 0.6855 (MCSE 0.0104)
  against the exact 0.6901, mean estimate 1.4930 (MCSE 0.0136); the false
  positive rate 0.064 (MCSE 0.0055) against 0.05.
- Balanced REML with Satterthwaite t, 200 data sets: 0.44 (MCSE 0.0351)
  against the exact cluster-mean t power 0.4902 of
  `measurement.design.cluster_treatment_power`.
- Dropout `expit(-1.2 + 0.6 y + 0.3 arm)`: 29.4 of 50 planned observations
  kept, power 0.5985 (MCSE 0.0110), mean estimate 1.4883 (MCSE 0.0154),
  unbiased within 4 MCSE; a data-independent dropout keeps 29.5625 observations
  against the exact 29.6258 (MCSE 0.0902).
- A rerun with a second seed stream, a separate generator and dense per-cluster
  GLS: 0.6125 (MCSE 0.0141) against 0.5985; the REML power 0.62 (MCSE 0.0396,
  150 data sets) against 0.56 (MCSE 0.0405) from the separate generator.

References: [REF-WAUDBY-SMITH-RAMDAS-2024], [REF-BATES-ETAL-2015].
