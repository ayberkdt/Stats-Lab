# ADR-0273: Unbalanced operator layouts of a destructive study and balanced nested layouts of any depth

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.quality_control.msa_destructive_operators` and `measurement.quality_control.msa_destructive_intervals`
treat operators crossed with batches in a destructive study only when every
operator reads the same number of parts of every batch. `measurement.quality_control.msa_unbalanced_nested`
fits unbalanced two-stage and three-stage nested layouts by restricted maximum
likelihood, and `measurement.quality_control.msa_intervals` and `measurement.quality_control.msa_nested_destructive`
have the balanced three-stage ANOVA with Satterthwaite intervals. Two cases were
left open: a destructive operator layout with unequal numbers of parts per
operator and batch (and cells not run, which includes batches read by one
operator only), and a balanced nested layout with four or more stages.

No source was read for this change. The restricted likelihood is written
directly, the sums of squares of the unbalanced estimator follow the idea of the
fitting-constants method of Henderson (named, not read, the construction is
derived here), the expectations of quadratic forms are exact trace identities,
and the Satterthwaite construction is the one already in the library
([REF-SATTERTHWAITE-1946], not read). Everything is derived here and checked by
independent routes in the tests.

## Decision

1. **A new module `measurement.quality_control.msa_operator_layouts` (layer 5)**, standard
   library only, using `uncertis.numerics.linalg`, `uncertis.stats.distributions`, and the
   interval functions of `measurement.quality_control.msa_nested_destructive`. It changes no
   existing module. Public names, exported from `uncertis.measurement`:
   - `unbalanced_operator_restricted_loglik`, `unbalanced_operator_score_information`,
     `fit_unbalanced_operator_reml` and `UnbalancedOperatorRemlFit`: the
     restricted likelihood of operators crossed with batches and parts nested in
     batches with any counts `n_ij >= 0`, evaluated on the cell means and the
     within-cell sum of squares, its REML score and expected information, Fisher
     scoring with boundary handling, Wald intervals on the log scale
     [EQ-MEAS-MSA-060], [EQ-MEAS-MSA-061];
   - `unbalanced_operator_anova` and `UnbalancedOperatorAnova`: ANOVA-type
     estimators from reductions in sums of squares with exact expected values
     [EQ-MEAS-MSA-062];
   - `multistage_nested_study`, `MultiStageNestedStudy` and
     `multistage_expected_mean_squares`: expected mean squares, moment components,
     exact variances, Satterthwaite degrees of freedom and intervals of a balanced
     nested layout with any number of stages [EQ-MEAS-MSA-063], [EQ-MEAS-MSA-064];
   - `simulate_unbalanced_operator_layout` and `UnbalancedOperatorSimulation`:
     seeded bias and coverage [EQ-MEAS-MSA-065].
2. **The part and repeatability variances stay merged** as one `within`
   variance, as in the balanced module: the covariance of the readings depends
   on their sum only.
3. **The restricted likelihood has the flat-prior convention** of
   `measurement.nested_restricted_loglik` (without the `log N` term of the
   density of orthonormal contrasts), so that the two modules report equal
   values where both apply.
4. **Components that cannot be separated are refused, not fitted.** When every
   batch is read by one operator only the batch and interaction structures
   coincide; the REML fit with the interaction and the ANOVA-type system are
   refused with an error, and `include_interaction=False` gives batches nested
   in operators. With one reading per cell the interaction and the within
   variance are not separable and the fit with the interaction is refused.
5. **The ANOVA-type estimator is unbiased and unconstrained.** Negative
   estimates are reported as computed. For an unbalanced layout it has no
   closed-form variance in this module and no interval.
6. **The multi-stage layout must be balanced.** Unbalanced nested layouts of
   more than three stages are not covered.

## Consequences

- The REML work is `O(C^3)` per iteration for `C` non-empty cells, not `O(N^3)`;
  a fit with 10 cells takes about 0.05 s, so a simulation of 150 data sets takes
  a few seconds.
- REML estimates of the operator, batch and interaction components are often on
  the boundary with a few operators or batches (in 150 simulated sets of 3
  operators and 4 batches the operator estimate was zero in 30, the batch in 13
  and the interaction in 34). The Wald intervals are conditional on an interior
  estimate, conservative for components with few units (coverage 1.000, 0.993
  and 0.991) and are not corrected; small-sample corrections of the REML
  intervals are not provided.
- The ANOVA-type estimators depend on the order of the reductions: this is the
  main-effects-adjusted-for-each-other, interaction-last order, and another
  order would give other estimators of the same components.
- The Satterthwaite intervals of the differences of mean squares in a
  multi-stage layout are approximate; seeded coverage for four stages was 0.941
  to 0.957 at the layout tested and that is not a guarantee for other sizes.
- The Gram test for identifiability is numerical (relative pivot `1e-10`).

## Verification evidence

`tests/test_measurement_msa_operator_layouts.py` (31 tests). No roadmap
fixture covers this package, so no `FX-` identifier is used; the oracles are
named in the test module.

- Restricted likelihood against the dense `N x N` form from the full covariance
  (20 readings, 10 cells, 3 operators, 4 batches, one cell empty): relative
  difference 3.9e-16 at five variance vectors including two with zero
  variances. Score against the dense `P` formula 4.0e-15, information 7.0e-16,
  score against central differences 3.2e-10. Over 1200 seeded data sets the
  mean of each score is within 1.35 Monte Carlo standard errors of zero and the
  ten entries of the covariance of the score differ from the information by at
  most 2.53 standard errors.
- REML of a balanced 3 x 4 x 3 layout against `destructive_operator_study`:
  4.6e-16 relative, the ANOVA-type estimator 6.5e-15. A 5^4 log grid never
  exceeds an interior fit, the scaled score is 5.4e-14. A boundary fit has score
  -0.797 for the interaction at zero and a 5^3 grid over the others never
  exceeds it. Batches nested in operators (14 readings) against `fit_nested_reml`
  for an interior and a boundary data set: estimates within 3.4e-13 relative,
  restricted likelihoods equal within 1e-9.
- ANOVA-type sums of squares against `y' A y` of dense projectors of the full
  design: 7.2e-15 with the interaction and 4.7e-15 without; coefficients
  against `tr(A K_k)`: 6.6e-15 and 8.1e-15; the exact expectations return the
  true variances within 1e-10. Layouts with every batch read by one operator
  are refused.
- Simulation of 150 sets (seed 20261203, truth 1.4, 2.2, 0.9, 1.1): ANOVA-type
  means 1.650, 2.143, 0.727 and 1.093 within 2.25 standard errors of the truth,
  REML means 1.679, 2.131, 0.709 and 1.054 (interaction 3.2 standard errors
  low), Wald coverage 1.000, 0.993, 0.991 and 0.940.
- Four stages (sizes 3, 2, 2, 2): sums of squares 7.9e-16, expected mean squares
  2.8e-16, variances of the component estimators 2.4e-16 and degrees of freedom
  exactly equal to the dense quadratic-form moments; three stages equal
  `nested_gauge_study` exactly; five stages have coefficients 24, 8, 4, 2, 1.
  Over 1000 seeded sets the means are within 2.54 standard errors of the truth,
  the variances within 2.87 standard errors of the exact ones and the 95 %
  Satterthwaite intervals covered 0.950, 0.947, 0.941 and 0.957.
