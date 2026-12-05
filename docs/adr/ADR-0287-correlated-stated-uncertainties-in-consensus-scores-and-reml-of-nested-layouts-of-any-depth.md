# ADR-0287: Correlated stated uncertainties in consensus scores, and REML of unbalanced nested layouts of any depth

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.quality_control.interlaboratory` fits a consensus value to results whose stated
uncertainties are independent (with correlated laboratory effects as an option)
and `measurement.proficiency_scores` takes the covariance of one participant
with the assigned value as a number the caller must supply. Laboratories that
calibrate against one reference standard or share a correction factor report
results whose stated uncertainties are themselves correlated: the joint
covariance of the results has off-diagonal entries that do not belong to the
laboratory effects. No function returned the consensus and the scores of every
laboratory from such a covariance.

`measurement.quality_control.msa_unbalanced_nested` fits two-stage and three-stage unbalanced
nested layouts by REML. A gauge study with a day, a run, a part and a reading
has four stages; the ledger listed unbalanced nested layouts of more than three
stages as not started.

No source was read for this change. The generalized-least-squares estimator, the
matrix determinant lemma, the inverse of a compound-symmetric block and Fisher
scoring are classical and were not read; every formula used is derived here and
checked by an independent route in the tests.

## Decision

1. **New module `measurement.comparison.proficiency_correlated` (layer 5)**, standard
   library only, using `uncertis.numerics.linalg` and `measurement.comparison.proficiency`. It
   changes no existing module; the public names are exported from
   `uncertis.measurement`:
   - `stated_covariance` and `shared_standard_covariance`: the joint
     covariance `U = D R D` from stated correlations, or from reference
     standards shared by groups of laboratories [EQ-MEAS-MSA-070];
   - `joint_consensus` and `JointConsensus`: the generalized-least-squares
     consensus of `S = U + tau^2 I`, its uncertainty `1 / sqrt(1' S^-1 1)`, its
     weights and the covariance of every result with it, which equals the
     variance of the consensus [EQ-MEAS-MSA-070];
   - `joint_scores`, `JointScores` and `JointScore`: `z`, `zeta` and `E_n` of
     every laboratory against the consensus it helped form, against a linear
     consensus with given weights, or against an external value with stated
     covariances, with `Var(x_i - x_pt) = U_ii (+ tau^2) + u(x_pt)^2 - 2
     cov(x_i, x_pt)` [EQ-MEAS-MSA-071];
   - `joint_score_study` and `JointScoreStudy`: the seeded coverage of `|zeta|`
     for the joint formula and for the analyst who ignores the covariance
     [EQ-MEAS-MSA-072].
2. **New module `measurement.quality_control.nested_reml_depth` (layer 5)**, standard library
   only, independent of the first:
   - `nested_depth_restricted_loglik`: the restricted likelihood of a nested
     array of any depth `s >= 2` by a recursion over the tree, in `O(N)`
     [EQ-MEAS-MSA-073];
   - `nested_depth_score_information`: the REML score and expected information
     of the `s` variances from the unit sums of the inverse of one group block
     at a time [EQ-MEAS-MSA-074];
   - `fit_nested_depth_reml` and `NestedDepthFit`: Fisher scoring on the log
     variances with the boundary rule of the existing fit, Wald intervals on the
     log scale and the covariance of the estimates [EQ-MEAS-MSA-075];
   - `nested_depth_reml_study` and `NestedDepthStudy`: seeded bias and coverage
     [EQ-MEAS-MSA-076].
3. **The shared part of a stated uncertainty cancels from the difference to a
   consensus that includes it.** `cov(x_i, mu_hat) = 1 / 1' S^-1 1` for every
   laboratory, so `Var(x_i - mu_hat) = U_ii - 1 / 1' S^-1 1` and a standard
   shared by all laboratories does not appear in it. The function returns the
   variance it used with each score.
4. **Two conventions for `tau^2` in the denominator.** The default keeps the
   stated uncertainty of the laboratory only, as `proficiency_scores` does;
   `include_dark=True` adds `tau^2` and gives the exact variance of the
   deviation under the model. With a `tau^2` above most `u_i^2` the default
   leaves a non-positive variance; the score is then `nan` with a note instead
   of an exception, so the other laboratories are still scored.
5. **Existing results are reproduced, not replaced.** With a diagonal `U` the
   scores equal `proficiency_scores` with `participant_covariance`; at two and
   three stages the likelihood, score, information and fit equal those of
   `msa_unbalanced_nested`, and the seeded study equals `nested_reml_study`.
6. **Singular information is refused, not inverted.** A layout in which every
   unit of a stage has one child cannot separate that stage from the next. The
   squared Cholesky pivots of the information are compared with its diagonal
   (threshold `1e-9`); a layout that fails gets a note and no interval.

## Consequences

- The joint covariance is an input. The module does not estimate correlations
  between stated uncertainties from data, and `tau^2` is stated, not estimated;
  `consensus_value` and `fit_group_correlation_consensus` estimate it for
  independent effects and for within-group correlation.
- The coverage statement of `zeta` is exact only when the covariance is the true
  one; a covariance assumed diagonal while the results share standards misses
  the nominal coverage in both directions (0.934 to 0.983 in the study).
- The independent formula is conservative for results that share standards
  (0.973 to 0.995 against 0.95), because the shared part sits in its denominator
  and not in the difference.
- The score and information are evaluated with the dense inverse of one group
  block, so the cost grows as the cube of the largest group; the likelihood
  itself is linear in the readings. Very large groups need a sparse recursion
  for the information, not provided.
- The Wald intervals are large-sample statements and are conservative for the
  upper stages when the layout has few units (coverage 1.000 for two stages in
  the 60-set study); no small-sample correction is given.
- Not covered: estimation of the correlation of the stated uncertainties, scores
  with an assigned value from a robust estimator whose covariance with a result
  is not linear, crossed random effects, heterogeneous repeatability by cell,
  and modified large-sample intervals for the variance components.

## Verification evidence

`tests/test_measurement_correlated_scores_nested_depth.py`
(FX-06-PT-CONSENSUS, FX-06-NIST-NESTED):

- FX-06-PT-CONSENSUS, diagonal `U`: weighted mean 10.155810789 (stored
  10.15581079), `mu_DL` 10.243415555 and `mu_PM` 10.246172793 at the stored
  `tau^2` (stored 10.24341556 and 10.24617279), all within half a unit of the
  last stored digit; score case with an external value: `z` 1.4,
  `zeta` 2.599734734 and `E_n` 1.299867367, equal to the stored values within
  half a unit.
- Diagonal reduction: `z`, `zeta` and `E_n` of all six laboratories equal
  `proficiency_scores` with `participant_covariance` within 2.2e-16 relative,
  `zeta` equals `zeta_score` of the leave-one-out consensus within 2.1e-14, and
  with the DL `tau^2` 0.045688 and `include_dark` the existing function with
  `u' = sqrt(u^2 + tau^2)` within 1.7e-16.
- Exact rational arithmetic on six laboratories with shared standards (0.08 for
  laboratories 1 to 3, 0.05 for 4 and 5): mean, variance and six weights within
  8.3e-17 at `tau^2` 0 and 0.02, `cov(x_i, mu_hat) = Var(mu_hat)` as exact
  rational equality, deviation variance `(e_i - a)' S (e_i - a)` within 6.8e-18
  (consensus weights and weights 1/6); consensus 10.25099 with `u` 0.045774
  against 10.15581 with 0.026194 for the independent analysis.
- Seeded coverage (20000 sets, seed 20261203, standard error 0.0015): joint
  `zeta` 0.9493, 0.9492, 0.9499, 0.9516, 0.9514, 0.9511, means within 0.0052 of
  zero, standard deviations 0.9927 to 0.9985; independent formula 0.973 to
  0.995; joint formula with a wrongly diagonal covariance 0.934 to 0.983.
- Nested layouts of four stages (32 readings) and five stages (42 readings):
  restricted likelihood equal to the dense `N x N` formula within 4.8e-15 and
  2.8e-15, score within 4.9e-15 and 5.7e-15 and information within 2.8e-15 and
  2.9e-16 of the dense `P` expressions, score against central differences within
  2.9e-9 and 1.1e-8; over 800 seeded sets the mean score is within 2.14 and the
  score covariance within 2.05 standard errors of zero and of the information.
- At three stages likelihood, score, information, estimates and boundary equal
  `msa_unbalanced_nested` within 9.8e-15 and 2.0e-12 relative; FX-06-NIST-NESTED
  probe-2362 daily means (5 wafers, 2 runs, 6 days): repeatability 0.036168
  (stored 0.03617), equal to the pooled standard deviation within 6.5e-15.
- Fits against a Nelder-Mead maximum of the dense likelihood from another
  start: four stages -57.961185 (difference 6.9e-13, estimates within 2.0e-6
  relative), five stages -66.615122 (6.8e-13, 7.2e-7), a boundary fit with two
  components at zero -56.544745 (2.4e-13); balanced layouts equal the moment
  estimators within 7.1e-16 and 3.1e-13; covariance equal to the exact rational
  inverse of the dense information within 3.8e-16; a confounded layout gets no
  interval and a note.
- Seeded study (eight groups, four stages, 60 sets, seed 20261203): biases 0.106,
  0.027, -0.042, 0.0054 with standard errors 0.168, 0.086, 0.041, 0.019, coverage
  0.946, 1.000, 1.000, 0.950; at three stages the same seed equals
  `nested_reml_study` within 3.2e-9 relative.
