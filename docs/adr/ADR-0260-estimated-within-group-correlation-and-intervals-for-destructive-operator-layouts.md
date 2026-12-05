# ADR-0260: An estimated within-group correlation and intervals for the destructive layout with operators

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0228 added a consensus value for laboratories whose effects are
equicorrelated inside groups, with the correlation stated by the analyst.
ADR-0245 added the layout in which operators read different parts of each
batch, with moment estimators of the operator, batch and interaction
components but no intervals. Two items were left open: the within-group
correlation had to be known, and the components of the destructive layout had
no confidence limits.

No source was read for this change. Restricted maximum likelihood and the
Satterthwaite approximation are classical and are labelled as not re-read;
the block form of the restricted likelihood, the coefficients of each quantity
in the mean squares and the conservative upper limit are derived here and
checked by independent routes in the tests.

## Decision

1. **A new module `measurement.comparison.consensus_group_reml` (layer 5)**, standard
   library only, that does not change `measurement.comparison.consensus_correlated`:
   - `group_restricted_loglikelihood`: the restricted log-likelihood of
     `(tau^2, rho)` written block by block with the Sherman-Morrison identity,
     in `O(n)` with no matrix [EQ-MEAS-MSA-050];
   - `fit_group_correlation_consensus`, `GroupCorrelationFit`: the REML
     estimates of `tau^2` and `rho` (either can be fixed), the consensus value
     at that pair, its standard uncertainty and weights, the maximum at
     `rho = 0` and twice the log-likelihood gain over it
     [EQ-MEAS-MSA-050], [EQ-MEAS-MSA-051].
2. **A new module `measurement.quality_control.msa_destructive_intervals`** that reuses
   `measurement.quality_control.msa_nested_destructive.satterthwaite_interval` and
   `measurement.mls_interval` without changing them:
   - `destructive_operator_intervals`, `DestructiveOperatorIntervals`:
     Satterthwaite intervals for the operator, batch, interaction and within
     components, for the variance of a reading and for the non-batch sum, and
     modified large-sample intervals for the sums with non-negative
     coefficients [EQ-MEAS-MSA-052];
   - `simulate_destructive_interval_coverage`,
     `DestructiveIntervalCoverage`: seeded coverage of those intervals
     [EQ-MEAS-MSA-053].
3. **`rho` is searched on `[-1/(m-1), 1]`.** `m` is the largest group; at
   `rho = 1` the covariance is still positive definite because the stated
   uncertainties are positive. At `tau^2 = 0` the correlation is not
   determined and is reported as `nan`; a gain in the restricted
   log-likelihood below 1e-10 over `tau^2 = 0` is not counted as a positive
   `tau^2`.
4. **The consensus uncertainty is conditional on the estimated pair.** It is
   the uncertainty of [EQ-MEAS-MSA-033] at `(tau^2, rho)` and does not carry
   their estimation error.
5. **The intervals of differences of mean squares are approximate.** The
   Satterthwaite interval of an operator, batch or interaction component is
   not exact; when its estimate is not positive the interval is `[0, U]` with
   `U` the upper end of the positive-coefficient part.

## Consequences

- The correlation of laboratories that share a reference no longer has to be
  known. Five groups carry little information about it: in the seeded study
  the interval with the estimated pair covers 0.831 of 160 sets at the
  nominal 0.95, against 0.919 with the true pair (0.945 over 4000 sets). The
  shortfall is reported, not corrected; no small-sample correction of the
  interval (Kenward-Roger type) is provided.
- `lr_independent` is a statistic, not a test: its null distribution is not
  chi-square because `tau^2 = 0` and `rho = 0` lie on the boundary.
- The REML surface can have a ridge between `tau^2` and `rho`; the fit uses a
  grid and nested golden-section searches and has not lost to a grid
  maximum in any of 40 seeded layouts, but it is not proved to find the
  global maximum, and the restricted likelihood is not guaranteed unimodal.
- The Satterthwaite interval of the non-batch sum (operator, interaction and
  within) covers 0.883 of 400 seeded studies; the modified large-sample
  interval of the same sum covers 0.958 and should be preferred.
- A component that is exactly zero is covered only when its estimate is not
  positive (coverage 0.60 for the operator and the interaction when both are
  zero); this is a property of any interval with a positive lower end and is
  not hidden.
- Part and repeatability still get no interval of their own; unbalanced
  operator layouts, correlated errors of the stated uncertainties and
  small-sample corrections of the REML Wald intervals are not provided.

## Verification evidence

`tests/test_measurement_consensus_group_reml.py` (no roadmap fixture; oracles
recomputed in the tests; 17 tests, about 16 s):

- The block restricted log-likelihood equals the dense formula (`solve_spd`
  and `log_det_spd` of the full covariance) within 1.8e-15 relative at five
  pairs `(tau^2, rho)` from -0.4 to 0.95, equals the log-likelihood of
  explicit orthonormal Helmert contrasts after the stated constant within
  2.0e-15, and agrees at 1e-12 for groups of sizes 4, 1, 2 and 1.
- For eight results in groups of 3, 3 and 2 the fit (`tau^2 = 0.18189`,
  `rho = 0.86599`, restricted log-likelihood 4.31254) is not exceeded by a
  60 x 48 grid of the dense likelihood (best grid value 4.31152), by a 3 x 3
  stencil of step 1e-4, and its central-difference scores are -1.6e-7 and
  1.2e-7; on 40 seeded layouts no point of a 41 x 81 grid beats it (largest
  excess 0).
- `mu` 10.410945055728 and `u` 0.2401139797 equal `correlated_consensus` at
  the estimated pair (weights within 1e-12); with `rho = 0` the REML
  `tau^2` is 0.1539705350 against 0.1539705364 of `consensus_value` and `mu`
  10.420787703185 against 10.420787703212; consistent results give
  `tau^2 = 0` and `rho = nan`; identical laboratories in a group put `rho` at
  1.
- Seeded coverage (five groups, `tau^2 = 1`, `rho = 0.6`, 160 sets, seed
  20261203): 0.919 with the true pair (standard error 0.017; 0.945 over 4000
  sets, standard error 0.003) and 0.831 with the estimated pair.

`tests/test_measurement_msa_destructive_intervals.py` (no roadmap fixture;
oracles recomputed in the tests; 11 tests, about 19 s):

- The coefficients inserted into the exact expected mean squares return the
  six quantities within 1.7e-16 relative; `sum c_k^2 2 E_k^2 / nu_k` equals
  the variance `2 tr((M Sigma)^2)` of the dense quadratic form for all six
  within 2.3e-15 (3 operators, 3 batches, 2 parts); all coefficients of the
  total and the non-batch sum are non-negative for `o, b, n` up to 7, 5, 4.
- The within interval equals `nu MS / chi^2` with quantiles from bisecting the
  chi-square distribution function (0.601253276024 and 1.581021317607 at
  level 0.9, relative difference below 1e-10), its pivot probability is 0.9
  to 1e-9, and the one-term modified large-sample interval equals it.
- A non-positive estimate gives `[0, U]` with `U` equal to the interval of the
  positive-coefficient part.
- Seeded coverage (400 studies of 4 operators, 5 batches and 3 parts, seed
  20261203, standard error 0.011): Satterthwaite 0.948, 0.963, 0.955, 0.953,
  0.948 and 0.883 for operator, batch, interaction, within, total and the
  non-batch sum; modified large-sample 0.953, 0.953 and 0.958 for within,
  total and the non-batch sum. With the operator and interaction components
  zero (seed 7) the Satterthwaite coverage of those two is 0.595 and 0.605.
