# ADR-0245: Unbalanced nested layouts by REML and operators in a destructive layout

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0228 gave Satterthwaite intervals for the balanced nested gauge layout and
exact intervals for the balanced destructive layout (batches as the sampling
unit, the repeatability not identified). It left two items open: nested and
destructive layouts in which the cells hold different numbers of readings, where
the ANOVA estimators no longer have simple expectations, and a destructive
layout in which several operators read parts of the same batches, where each
part can be read by one operator only.

No source was read for this change. The formulas are derived here and checked
by independent routes in the tests; restricted maximum likelihood is named after
the reference in the references file, which was not read.

## Decision

1. **A new module `measurement.quality_control.msa_unbalanced_nested` (layer 5)**, standard
   library only, that uses `numerics.linalg.inverse_spd` and changes nothing existing:
   - `nested_restricted_loglik`: the restricted likelihood (integrated over the
     mean with a flat prior) of a two-stage or three-stage layout with any
     numbers of readings and cells, in closed form group by group
     [EQ-MEAS-MSA-040];
   - `nested_score_information`: the REML score and the expected information
     with respect to the variances, from the units of each component and the
     inverse of one group block at a time [EQ-MEAS-MSA-041];
   - `fit_nested_reml` and `NestedRemlFit`: Fisher scoring on the log variances
     with step halving, boundary components fixed at zero and released by their
     score, Wald intervals on the log scale for the components and their sum,
     and the generalized least-squares mean [EQ-MEAS-MSA-041],
     [EQ-MEAS-MSA-042];
   - `nested_reml_study` and `NestedRemlStudy`: a seeded study of bias and
     coverage for a given shape and variances [EQ-MEAS-MSA-042].
2. **A new module `measurement.quality_control.msa_destructive_operators` (layer 5)**:
   `destructive_operator_study` and `DestructiveOperatorStudy` for operators
   crossed with batches and parts nested in batches (each part read once), with
   the expected mean squares and the moment estimators of the operator, batch
   and interaction components and of the within sum [EQ-MEAS-MSA-043]; the part
   and repeatability components are separated only by a repeated mean square
   and are otherwise bounded [EQ-MEAS-MSA-044]; `simulate_destructive_operator_study`
   averages the estimators over seeded data.
3. **Boundary estimates are labelled and have no interval.** A variance fixed at
   zero is listed in `boundary`; the intervals of the others are conditional on
   it. The repeatability is never fixed at zero: if it reaches the floor the fit
   states it and gives no interval.
4. **The destructive layout with operators is balanced.** Unbalanced counts
   are available only for the layouts without operators, through the two-stage
   REML with batches as groups.

## Consequences

- The Wald intervals are large-sample statements. Variances at the top of the
  hierarchy rest on few groups: in the example of the guide, five groups give a
  group variance interval from 2.5e-8 to about 13 000. In 120 seeded three-stage
  studies with eight groups the group and the cell variance were on the
  boundary in one data set each and the cell variance interval covered 119
  times in 119, which is conservative.
- Fisher scoring uses the expected, not the observed, information, so the
  intervals do not change with the realised data beyond the estimates; there
  is no small-sample correction (Kenward-Roger type) for a nested layout.
- The likelihood may have several maxima in a layout with very few groups; the
  fit is started at the pooled within-cell variance and a second maximum is not
  searched for. The tests compare the fit with a likelihood grid.
- The expected information is evaluated with dense blocks of one group, so the
  cost grows with the cube of the largest group; groups of several hundred
  readings are slow.
- In the layout with operators the part-to-part and repeatability variances
  cannot be separated by any amount of data; the repeated study of the same
  gauge is part of the interface. The operator-by-batch component can be
  negative and is reported as computed. Intervals for the components of this
  layout, unbalanced counts per cell and a REML fit with a fixed operator
  effect are not provided.

## Verification evidence

`tests/test_measurement_msa_unbalanced_nested.py` (no roadmap fixture; oracles
recomputed in the tests):

- Restricted log-likelihood against the dense restricted likelihood in exact
  rational arithmetic (23 readings in three stages, 15 in two, seven variance
  vectors including zero variances): largest relative difference 3.5e-15
  (asserted 1e-12).
- Score against the exact dense `P` matrix: largest difference 2.7e-15
  (relative to one plus the absolute score, asserted 1e-10); expected
  information 7.1e-16 (relative, asserted 1e-10); score against central
  differences of the log-likelihood 1.7e-8 (asserted 1e-6).
- Information as the covariance of the score over 1500 seeded three-stage data
  sets (seed 2026, four groups of two cells): the six entries differ from the
  information by -0.95, -2.70, 0.84, -0.82, 0.59 and -0.69 Monte Carlo standard
  errors (asserted 4), and the three score means lie within 4 standard errors.
- Balanced agreement: six groups of four cells of three readings equal the
  estimates of `nested_gauge_study` to 1.2e-15 (relative, asserted 1e-8) and
  the log standard errors equal the exact `2 E^2 / nu` forms to 4.3e-16
  (asserted 1e-8); seven groups of four readings equal the one-way ANOVA with
  log standard errors 0.611112 and 0.308607 equal to the closed forms.
- Maximum: no point of a 7 by 7 by 7 grid of log variances beats the fit
  (restricted log-likelihood -38.9902) and its best point is the fit; the
  scaled score is 7e-12 at most; a 121 by 121 grid in two stages peaks at the
  fit; a data set with equal group means has a zero group variance and the
  pooled variance as repeatability (relative 1e-7); a three-stage data set on
  the boundary has score -0.505 for the group variance at zero and its other
  two variances are the grid maximum.
- Seeded studies (seed 20261203, level 0.95): two stages, 200 data sets of 12
  groups, bias -0.033 (standard error 0.078) and 0.021 (0.023), coverage 0.970
  over 198 intervals and 0.960, total 0.930 (0.018); three stages, 120 data sets
  of 8 groups, bias 0.130 (0.163), -0.130 (0.078) and 0.042 (0.027), coverage
  0.975, 1.000 and 0.958, total 0.908 (0.026).

`tests/test_measurement_msa_destructive_operators.py` (no roadmap fixture):

- Sums of squares equal `y' M y` of dense projection matrices and the traces
  equal the degrees of freedom; expected mean squares equal `tr(M Sigma) / df`
  of the dense covariance for three variance sets, largest relative difference
  8.9e-16 (asserted 1e-12); two parameter sets with one part-plus-repeatability
  sum have equal covariance matrices; inserting the expected mean squares into
  the estimators returns the components at 1e-13.
- The ANOVA equals `crossed_gauge_study` with batches as parts at 1e-12 for
  three operators, four batches and two parts per cell.
- Seeded simulation (1500 data sets, seed 20261203, 4 operators, 5 batches, 3
  parts): the means of the four estimators differ from the truth by -1.40,
  1.04, 0.36 and 1.49 Monte Carlo standard errors (asserted 4).
