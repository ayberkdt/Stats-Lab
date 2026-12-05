# ADR-0218: Split-plot analysis with Kenward-Roger and second-order carryover designs

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

Work package 07 of the measurement roadmap covers classical designs of
experiments. The split-plot code of `measurement.design.split_plot.layout` analyses balanced
two-level plans through the two error strata and notes that the
Kenward-Roger correction is not needed there; the Kenward-Roger test of
`stats.inference.regression.mixed_models` (ADR-0196) is not yet connected to a split-plot
layout, so an unbalanced layout (unequal numbers of whole plots per level,
missing sub-plot runs) has no analysis with defensible denominator degrees of
freedom. The crossover code of `measurement.design.blocking.crossover` (ADR-0200) estimates direct
and first-order carryover effects only, and offers no check of the counts of
treatments at distance two or any extra-period construction.

## Decision

1. **New module `measurement.design.blocking.kenward_roger`**,
   standard library only, importing `stats.inference.regression.mixed_models` through
   `uncertis.stats.inference` and `measurement.design.blocking.crossover` without editing either:
   - `analyze_split_plot_kr`: REML fit of the cell-means model with a random
     whole-plot intercept and Kenward-Roger tests of the whole-plot factor A,
     the split-plot factor B and A:B on unweighted-mean contrasts, with the
     naive F of the unadjusted covariance on `n - cells` degrees of freedom
     beside it [EQ-MEAS-DOE-050];
   - `classical_split_plot_anova`: the classical balanced F tests, the oracle
     of the identity with Kenward-Roger [EQ-MEAS-DOE-051];
   - `analyze_crossover_carryover`: least squares for direct, first- and
     second-order carryover (`max_order` 0, 1 or 2) in exact rational
     arithmetic [EQ-MEAS-DOE-052];
   - `extra_period_design`, `complete_permutation_design` and `lag_balance`
     [EQ-MEAS-DOE-053].
2. **Refusals instead of guesses.** A layout with an empty cell, a whole plot
   in two levels of A or a REML whole-plot variance on the boundary is refused
   (the Kenward-Roger test does not exist there); a crossover design in which
   the effects are not all estimable is refused by the exact inversion.
3. **Derived here.** The hypotheses, the naive reference, the second-order
   model and the pair counts are derived here; the equality with the classical
   analysis and with a dense generalized inverse is checked in the tests, not
   claimed from a source.

## Consequences

- Split-plot designs with unequal whole-plot counts or missing runs can be
  analysed with small-sample denominator degrees of freedom. The Kenward-Roger
  test is an approximation in unbalanced layouts; the simulation below shows
  one configuration, not a general guarantee.
- Optimal split-plot design, non-regular aberration, partially balanced
  designs, random subject effects in crossover trials and carryover
  constructions beyond the extra-period and complete designs (for example
  designs balanced at lag 2 with few subjects) remain open in work package 07.
- The second-order carryover model has no interaction of carryover with
  treatment or period; estimability depends on the design (a Williams design
  of four treatments alone is saturated).

## Verification evidence

`tests/test_design_split_plot_kr.py` (no roadmap fixture exists for these
tools; the oracles are named in the module docstring of the test):

- Balanced identity (EQ-MEAS-DOE-051): three layouts, nine tests, the largest
  relative difference of the scaled Kenward-Roger F from the classical F is
  1.3e-10 (optimizer tolerance 1e-9), of the p-value 1.1e-10, of the
  denominator degrees of freedom 4.6e-14 (absolute); for seed 3 (3 x 3 whole
  plots, 4 levels of B) F_A = 1.43506 on (2, 6), F_B = 2.74292 on (3, 18),
  F_AB = 0.899620 on (6, 18); the classical function equals a plain-means
  recomputation at 1e-12.
- Unbalanced fit (EQ-MEAS-DOE-050): cell means equal a dense generalized
  least-squares solution to 8.9e-14 and the naive F of A to relative 1.3e-13
  (23 observations, whole plots 2, 4 and 3, Kenward-Roger denominator df
  6.0013).
- Type I error (EQ-MEAS-DOE-050): whole plots 2, 3 and 2, four levels of B,
  eight of 28 observations removed, sigma_w = 3, sigma = 1, 120 seeded
  replications, none skipped: Kenward-Roger 6/120 = 0.0500 (MCSE 0.0199),
  naive residual degrees of freedom 14/120 = 0.1167, 3.4 MCSE above 0.05.
- Crossover (EQ-MEAS-DOE-052): exact factors (direct, first, second) 8/3, 7,
  16 (Williams, 3 treatments, df 4); 17/57, 8/19, 15/19 (last period
  repeated, df 9); 1989/4928, 733/2464, 117/154 (two Williams designs of four
  treatments, last period repeated, df 19); 35/312, 7/39, 15/52 (all orders of
  four treatments, df 60); the factors equal a dense Moore-Penrose inverse to
  1.7e-13 at most; noise-free recovery 5e-16; `max_order = 1` equals
  `analyze_crossover`; a seeded simulation (300 replications) gives 2.7450,
  7.2490 and 16.520 against 2.6667, 7 and 16, within 0.44 MCSE.
- Balance (EQ-MEAS-DOE-053): the counts equal an `itertools` enumeration; all
  orders of t = 3, 4, 5 give (t - lag)(t - 2)! per ordered pair (6 and 4 at
  lag 1 and 2 for t = 4); the extra-period design of two Williams designs of
  four treatments has off-diagonal 2 and diagonal 2 at lag 1 and is not
  balanced at lag 2.
