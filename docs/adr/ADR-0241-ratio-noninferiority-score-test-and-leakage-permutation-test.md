# ADR-0241: A score test of a ratio of proportions against a margin and a permutation test for leakage between folds

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.comparison.noninferiority` (ADR-0195) tests a difference of two
proportions against a margin; its module notes say that no source read prints
a ratio test. A noninferiority claim on a risk ratio or a response ratio is
common, and the constrained maximum-likelihood estimate that the score
statistic needs has a different equation from the difference case. Separately,
`measurement.check_run_leakage` (ADR-0170) reports run and record identifiers
shared between calibration and validation sets; it cannot see information that
reaches the test fold through a shared condition the identifiers do not name.

No source was read for this change. Every formula is derived here and checked
by independent routes in the tests; the Farrington-Manning construction for a
difference in EQ-MEAS-INT-019 (read in REF-ANDERSON-2022-FM) is the model for
the score statistic.

## Decision

1. **A new module `measurement.comparison.noninferiority_ratio` (layer 5)**, standard
   library only:
   - `restricted_ratio_proportions` solves the constrained likelihood
     equation for `p1 = theta p2`; it is the quadratic
     `theta N p^2 - (x1 + n2 + theta (x2 + n1)) p + X = 0`, with the roots and
     the two end points of `[0, min(1, 1/theta)]` compared by the likelihood
     [EQ-MEAS-INT-060];
   - `ratio_noninferiority_test` computes the score statistic
     `(p1_hat - theta p2_hat) / sqrt(v0)` with the null variance at the
     constrained estimates, higher or lower is better, margin ratio in
     `(0, 1]` or `[1, inf)`; at a margin of 1 it is the pooled statistic of a
     test of equal proportions [EQ-MEAS-INT-061];
   - `ratio_test_size` enumerates the rejection region and the binomial
     probabilities over a boundary grid and an interior lattice of the null set
     and reports the largest rejection probability, its location, the region
     and the smallest distance of a statistic from the critical value
     [EQ-MEAS-INT-062].
2. **A new module `measurement.data.leakage_permutation` (layer 5)**:
   `leakage_permutation_test` reduces the test records to group means, labels
   groups seen or unseen in training, and compares the mean error of seen
   groups with that of unseen groups by the exact permutation distribution of
   the label (all `C(G, k)` assignments up to `max_exact`, otherwise a seeded
   sample) [EQ-MEAS-INT-063], [EQ-MEAS-INT-064].
3. **The test is one-sided and the unit is the group.** Records of one group
   share a seen label and are correlated, so permuting records would overstate
   the evidence.
4. **No interval, no continuity correction, no exact unconditional test** for
   the ratio, and no claim about the cause of a small p-value.

## Consequences

- A ratio claim can be tested without converting the margin to a difference,
  and the size of the score test is reported for the sample sizes at hand.
- The score test of a ratio exceeds the nominal level on the null boundary for
  small samples (largest size found 0.0290 to 0.0386 at `alpha = 0.025`); the
  report carries the number so that the user can decide, and the exact
  conditional or unconditional tests are not provided.
- The grid maximum of the size is a lower bound of the supremum.
- The leakage test rests on exchangeability of group errors with respect to
  the seen label. Groups of different difficulty reject it without leakage,
  and a large p-value does not show that the folds are independent.
- Not done: a confidence interval for the ratio, a stratified analysis, a
  continuity-corrected statistic, a test with a model-based adjustment for
  group difficulty, and a link of the permutation test to the record types of
  `measurement.data.interpretation_reports`.

## Verification evidence

`tests/test_measurement_ratio_leakage.py` (no roadmap fixture; oracles are
named without the `FX-` prefix):

- RATIO-MLE: over 520 tables (`n = (9, 12)`, `theta` 0.4, 0.8, 1, 1.6) the
  estimates equal bisection on the derivative of the log-likelihood to 1.6e-14;
  a golden-section search of the likelihood agrees to 1.2e-8 at four tables;
  no point of a 199-point grid has a larger likelihood; all-failure and
  all-success tables give the boundary values.
- RATIO-RAO: `z^2` equals the Rao statistic at four tables to a relative
  6.4e-15 (analytic scores) and 4.1e-9 (central differences, step 1e-6); the
  scores are in the ratio `-theta` to 1.8e-14.
- RATIO-ONE: at `theta0 = 1` three tables give the pooled statistic and the
  Pearson chi-square to a relative 2.2e-16, and the estimates equal
  `restricted_proportions` at a zero difference to 2.2e-16; a margin of
  `1 - 1e-9` changes `z` by 3.2e-9 (0.709327 at the pooled table); the size
  region at `n = (10, 14)` equals the pooled-statistic region.
- RATIO-TINY: the 1 x 1 table `(1, 0)` at `theta0 = 1/2` gives `p~ =
  (1/4, 1/2)`, `v0 = 1/4`, `z = 2` and `p = 0.0227501`; the other three
  tables give `z` 1, -1 and 0; the size is `1/8` at `(1/4, 1/2)`.
- RATIO-SIZE: at `n = (12, 12)`, `theta0 = 0.8` the rejection region (52
  tables) and the boundary and interior maxima (0.0290394 and 0.0219028) equal
  a second enumeration to a relative 1e-12, the smallest gap from the critical
  value being 0.0256; the largest sizes found at `alpha = 0.025` are 0.029039
  (12, 12), 0.031740 (20, 20), 0.034023 (30, 30) at `theta0 = 0.8`, 0.038649 at
  `theta0 = 0.5`, 0.026688 at `theta0 = 1` and 0.033995 for lower is better at
  `theta0 = 1.5`; a simulation of 40000 draws at the maximizing point of
  (20, 20) gives 0.031225 against 0.031740 (0.59 MCSE).
- LEAK-RANK and LEAK-DP: distinct errors give the 56 p-values `1/56 .. 1`
  and the exact sizes `j / 56`; with ties the p-value equals a subset-sum
  dynamic program exactly at three `(G, k)`; a 13-record case equals a
  `Fraction` computation.
- LEAK-SIZE and LEAK-POWER: iid errors on `{0, 1, 2}` (`G = 8`, `k = 4`) have
  exact size 0.014480, 0.040695, 0.149825 at `alpha` 0.05, 0.1, 0.25; the
  Bernoulli leaky design has exact power 0.430467 and the clean one exact size
  0.003752, simulations of 4000 studies being within 1.34 and 1.55 MCSE;
  continuous errors (12 groups, 6 seen) in a clean design have exact size
  46/924 = 0.049784 against 0.0267 in 600 studies (2.6 MCSE, the largest
  deviation in the file, with further runs of 2000 studies giving 0.0510,
  0.0415, 0.0520) and the leaky design rejects in 0.7733; the sampled branch
  (`G = 40`, `k = 20`, 20000 draws) gives 0.19269 against the dynamic-program
  value 0.19503 (0.83 MCSE).

References: [REF-ANDERSON-2022-FM], [REF-LAKKIS-LAKKIS-2022].
