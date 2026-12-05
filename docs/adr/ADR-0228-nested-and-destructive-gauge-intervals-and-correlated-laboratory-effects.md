# ADR-0228: Nested and destructive gauge intervals and correlated laboratory effects

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

Work package 06 of the measurement roadmap lists intervals for nested gauge
layouts, destructive layouts and correlated laboratory effects as not started.
The nested ANOVA (`nested_gauge_study`, ADR-0176) reports unconstrained moment
estimates without intervals, a destructive study (each part read once, so only
batches can be sampled) has no code, and the consensus model of
`measurement.quality_control.interlaboratory` takes a correlation matrix of laboratory effects
but offers no stated structure and no account of what ignoring it costs.

## Decision

1. **New module `measurement.quality_control.msa_nested_destructive` (layer 5)**, standard
   library only:
   - `satterthwaite_interval`: interval for a linear combination of
     independent mean squares by moment matching to a scaled chi-square,
     exact for one mean square; a non-positive estimate gives lower 0 and an
     upper bound from the positive-coefficient part [EQ-MEAS-MSA-030];
   - `share_interval`: interval for a share in `[0, 1]` (ratio of two linear
     combinations of the same mean squares) by inversion of a Wald statistic
     with Satterthwaite-type degrees of freedom (a heuristic, derived here)
     [EQ-MEAS-MSA-030];
   - `nested_gauge_intervals`: intervals for the repeatability, part,
     operator, gauge (repeatability plus operator) and total variances and for
     the gauge, part and operator shares of a nested study;
   - `destructive_gauge_study` and `destructive_gauge_intervals`: the one-way
     layout with batches as the sampling unit [EQ-MEAS-MSA-031], exact
     chi-square interval for the within-batch variance, exact `F` interval for
     the batch share, Satterthwaite intervals for the batch and total
     variances, and the declared non-identification of the repeatability: the
     result carries `identifiable = False` and the bound `[0, sigma_w^2]`
     unless a separate repeated study supplies a mean square
     [EQ-MEAS-MSA-032].
2. **New module `measurement.comparison.consensus_correlated`**: `correlated_consensus`
   (generalized least squares for `Sigma = tau^2 C + diag(u^2)` with `C` stated
   by groups and a within-group correlation or by pairs; `tau^2` stated or
   estimated by the existing estimators with the same `C`)
   [EQ-MEAS-MSA-033], `group_effect_covariance`, and in the result the
   independent-weights answer, its stated and true uncertainty, the coverage of
   its interval and the design effect [EQ-MEAS-MSA-034].
3. **Every construction is named in its result**; the Satterthwaite, share and
   estimated-`tau^2` intervals are approximations and say so; no interval is
   called exact except the single-mean-square, the within-batch and the
   batch-share intervals.
4. **No source is cited for a formula that was not read.** The registry
   records are marked derived here; the method name of Satterthwaite is cited
   as not read.

## Consequences

- A nested study now has intervals, but the share intervals are conservative
  for two of three shares and too short for the operator share in the
  simulated case (3 operator degrees of freedom); the numbers are in the
  registry and the tests.
- A destructive study cannot report a repeatability or a gauge ratio; it
  reports a bound until a repeated study is given. This is a property of the
  layout, shown by identical covariances and a singular information matrix.
- With correlated laboratories the consensus can have negative weights and an
  uncertainty larger than the independent model's; estimating `tau^2` from few
  correlated results leaves coverage below nominal (0.876 in the simulated
  case), which the result does not correct.
- Not done: unbalanced nested and destructive layouts, operators in a
  destructive layout, correlated errors of the stated uncertainties, estimating
  `rho` from the data.

## Verification evidence

Tests in `tests/test_measurement_msa_nested_consensus.py` (21 tests, about 18 s):

- FX-06-PT-CONSENSUS: `mu_DL = 10.24341556` and `tau2_DL = 0.04568831717`
  reproduced by `correlated_consensus` at `rho = 0` within half a unit of the
  stored digits; equal to `consensus_value` for DL, PM, ML, REML and FE at
  1e-12 (mean, `tau^2`, weights; uncertainty except ML).
- Dense routes (no roadmap fixture): nested and destructive sums of squares
  equal `y' A y` of projection matrices at 1e-12; expected mean squares equal
  `tr(A Sigma) / df` at 1e-11; the Satterthwaite degrees of freedom equal
  `2 E[L]^2 / Var(L)` with `Var(L) = 2 tr((M Sigma)^2)` at 1e-11 for three
  combinations; Fisher information of the destructive layout has determinant 0
  in exact rational arithmetic; the generalized least-squares solution equals
  the exact rational solution at 1e-10; the equicorrelated variance equals its
  closed form at 1e-12; the single-term interval equals `mls_interval` at 1e-12;
  the exact intervals satisfy their pivot equations at 1e-8 or better.
- Seeded coverage at 0.95 (Monte Carlo standard error in brackets): nested
  4 x 5 x 2, 250 draws: repeatability 0.948 (0.014), part 0.972, operator
  0.940, gauge 0.968, total 0.920, shares gauge 0.992, part 0.992, operator
  0.832; destructive 6 x 4, 1000 draws: within 0.946, share 0.953, batch 0.961,
  total 0.918 (0.007 at 0.95); consensus, 8 laboratories in groups 3, 3, 2,
  `rho = 0.7`, 4000 draws: modelled 0.954 against 0.95, ignored 0.835 against
  the analytic 0.823 (0.006), modelled with DL `tau^2` 0.876.
