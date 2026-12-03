# ADR-0340: A bootstrap covariance for the coefficients fitted with estimated weights

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.calibration_separate_covariance.separate_covariance_fit` weights
each standard by `r_j S_j^-1` with `S_j` estimated from its own replicates. The
covariance it returns treats the weights as known and understates the variance
of the estimate when the `r_j` are small (ADR-0337, [EQ-MEAS-CAL-114]). The
ledger listed a correction of that covariance among the things not started.

No source was read. No published small-sample correction is implemented under
its name; an analytic correction stays not started. What is built is a
parametric bootstrap of the variance of the feasible generalized least squares,
derived here. The classical facts used (the sample mean and covariance of
normal replicates are independent, the sample covariance is positive definite
almost surely for `r_j - 1 >= p`) were not read.

## Decision

1. **A new module `measurement.calibration_separate_bootstrap` (layer 5)**,
   standard library only, that calls `separate_covariance_fit` without
   changing it:
   - `separate_covariance_bootstrap` and `SeparateCovarianceBootstrap`: fit
     the data with separate weights, then `B` times redraw `r_j` readings per
     standard from `N(G_hat x_j + b_hat, S_j)`, re-estimate each `S_j` from the
     redrawn readings, refit, and report the covariance (divisor `B - 1`) of
     the refitted coefficients, the known-weights covariance beside it, their
     variance ratio, the bias of the bootstrap mean, and for each variance the
     Monte Carlo standard error `var * sqrt((k - 1) / B)` with `k` the sample
     kurtosis [EQ-MEAS-CAL-115]. It is random and its error shrinks like
     `B^-1/2`.
   - `separate_bootstrap_coverage_study` and `SeparateBootstrapCoverageStudy`:
     seeded coverage of the Wald region with the bootstrap covariance and with
     the known-weights covariance, from the same fits [EQ-MEAS-CAL-116].
2. **Refusals.** As for the fit (fewer than `p + 1` replicates, NaN, infinite
   and ragged readings, a singular `S_j`); `B` below 50 (a stated convention)
   is a `ValueError`, a non-integer `B` a `TypeError`.
3. **Only the separate weighting is bootstrapped.** With stated covariances the
   weights are known and the returned covariance is exact; pooling is not
   bootstrapped here.

## Consequences

- The bootstrap inherits the sampling error of the fitted `S_j`: at three
  replicates per standard it is still well below the true variance and its
  region does not reach the nominal level (below). It is an improvement on the
  covariance that treats the weights as known, not a correction to the nominal
  level.
- Cost: `B + 1` fits per call (about 0.3 ms per fit for six scalar standards on
  the development machine, measured with a scratch run).

## Verification evidence

No roadmap fixture covers this package. Tests in
`tests/test_measurement_calibration_separate_bootstrap.py` (11 tests):

- the fit of the module against a closed-form weighted line written in the
  test (1e-9); the bootstrap variances and the correlation of slope and offset
  against a dense simulation of the same world (closed-form line refits,
  another generator and seed, 3000 draws each) within 4 combined Monte Carlo
  errors; an injected defect that inflates each `S_j` by 1.3 in the redraws
  fails this test and the large-`r` test;
- seed reproducibility (equal output for equal seed, different for another),
  `known_covariance` equal to the covariance of the fit, and the relative
  Monte Carlo error falling by a factor between 2 and 8 from `B` = 100 to 1600
  (the expected factor is 4);
- 250 replicates per standard: bootstrap variance against the analytic
  known-weights variance with the true standard deviations, and the variance
  ratio near 1, within 4 relative Monte Carlo errors plus 0.05;
- refusals: `B` = 49, a float and a boolean `B`, one replicate, NaN, infinity,
  a count mismatch, too few replicates for two channels, ragged readings; the
  study refuses level 1 and NaN, 19 replications, a float count, `B` = 10, one
  replicate and a wrong number of covariances;
- regression guards of the seeded study (not theorems): seed 11, `r` = 3,
  150 replications, `B` = 100, the bootstrap region covers more than the
  known-weights region by over 0.05 and below 0.90; `r` = 30, 80
  replications, `B` = 50, both shares between 0.85 and 0.99.

Measured by seeded simulation (`separate_bootstrap_coverage_study`, seed 11,
500 replications, `B` = 100, `y = 2 x + 0.5` at standards 0 to 5 with standard
deviations 0.05, 0.1, 0.2, 0.4, 0.8, 1.6), nominal 0.95:

| replicates `r` | bootstrap region | known-weights region | slope variance ratio | offset variance ratio |
| --- | --- | --- | --- | --- |
| 3 | 0.696 | 0.526 | 2.53 | 1.86 |
| 5 | 0.834 | 0.772 | 1.46 | 1.16 |
| 10 | 0.892 | 0.872 | 1.15 | 1.04 |
| 30 | 0.942 | 0.942 | 1.05 | 1.02 |

Monte Carlo standard errors of the shares 0.010 to 0.023. The ratio here is
the mean over replications of the bootstrap variance over the stated one; it
is not the ratio of the true variance to the stated one of ADR-0337 (4.98,
2.07, 1.34, 1.07 for the slope at 2000 replications), which is larger, so the
bootstrap variance still understates the true one at small `r`.
