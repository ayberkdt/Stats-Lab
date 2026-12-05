# ADR-0301: Power by simulation for binary and count readings with a random cluster effect

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.design.power.mixed_unbalanced`, `measurement.design.power.mixed_random_slope` and
`measurement.design.power.mixed_informative_dropout` plan Gaussian readings in clusters, with a
random intercept, a random slope, unequal clusters and dropout. Many
measurement campaigns count events or record pass and fail readings per
cluster (a laboratory, a batch, a device), and the cluster has its own
level on the logit or log scale. The power of the usual cluster-level
analysis, a t test or a Wald test on cluster proportions or rates, had no
tool: the Gaussian formulas assume normal summaries with a variance that does
not depend on the mean.

No source was read for this change. The logit-normal and log-normal
mixtures, the Gauss-Hermite rule and the t and normal laws are classical and
were not read; every formula below is derived here and checked by an
independent route in the tests.

## Decision

1. **New module `measurement.design.power.mixed_cluster_response` (layer 5)**, standard
   library only, using `uq.modeling.gauss_hermite`, `stats.inference.t_test_power`,
   `stats.distributions.StudentT` and `measurement.design.cluster_treatment_power`. It changes
   no existing module except the exports of `uncertis.measurement.design`.
   - `cluster_summary_moments` and `ClusterSummaryMoments`: the mean and
     variance of the proportion or rate of a cluster, `E g(eta + u)` and
     `Var g(eta + u) + E v(g(eta + u)) / m`, by Gauss-Hermite quadrature,
     with the log-normal closed forms for counts [EQ-MEAS-PLAN-100];
     `cluster_summary_distribution`: the probabilities of the cluster total,
     small enough to enumerate [EQ-MEAS-PLAN-100].
   - `cluster_summary_power`: the normal-theory power of the pooled t test
     (noncentral t) and of the Wald test from those moments
     [EQ-MEAS-PLAN-101].
   - `simulate_cluster_response_power` and `ClusterResponsePowerRun`: the
     seeded simulation of both tests, with the estimated arm difference and
     the moments of the simulated summaries [EQ-MEAS-PLAN-102].
   - `gaussian_limit_power`: the Gaussian random-intercept power the model
     tends to [EQ-MEAS-PLAN-103].
2. **Binary readings** have `p = expit(b0 + b1 arm + u)` and a binomial
   total; **count readings** have the rate `exp(b0 + b1 arm + u)` per reading
   and a Poisson total with mean `m` times the rate (one unit of exposure per
   reading). The treatment effect `b1` is on the link scale; the tested
   difference is that of the arm means of the summaries, which the report
   gives as `marginal_difference` (it differs from the conditional
   difference at `u = 0`).
3. **Two tests.** The t test pools the arm variances and uses the Student-t
   critical value with `2 a - 2` degrees of freedom. The Wald test uses the
   unpooled variances and a normal critical value, so it is liberal with few
   clusters; the report keeps both so that the loss can be seen.
4. **The normal-theory power is an approximation and says so.** The
   summaries are skewed and their sample variance is correlated with their
   mean, so the simulated power differs from `cluster_summary_power`; the
   simulation is the reference and the approximation is for scanning.
5. **The Gaussian limit is stated and tested.** For `tau` small and `m`
   large the summary is nearly normal with between-cluster standard
   deviation `g'(eta) tau` and within-cluster variance `v(g(eta))`, and the
   power tends to `measurement.design.cluster_treatment_power` at those inputs
   (averaged over the arms); the gap falls like `tau^2` when `m` grows like
   `tau^-2`.
6. **Exact samplers.** Binomial and Poisson totals are drawn by inversion,
   visiting the support from the mode outward, so the cost is about one
   standard deviation of steps and large clusters are cheap. Any fixed
   visiting order of the support gives an exact draw.
7. **Failures.** A data set whose standard error is zero (for example all
   summaries equal to zero) is counted as a failure and a non-rejection, as
   in `measurement.design.SimulatedPower`.

## Consequences

- A simulation of 1500 data sets with 15 clusters per arm takes about one
  second for clusters of 12 readings and about two for 1600; the quadrature
  moments cost a few milliseconds with the rule cached.
- The arms have the same number of clusters, the cluster size is the same in
  every cluster, and the readings of a cluster are exchangeable; unequal
  clusters, a covariate, dropout, over-dispersion beyond the cluster effect
  and a random slope are not modelled.
- The tests act on cluster summaries, not on a generalized linear mixed model
  fit (`stats.inference.fit_generalized_linear_mixed_model` exists but is not
  simulated here), so the power is that of the summary-statistic analysis.
- Binary clusters with `p` near zero or one and counts with a very small
  mean produce many zero-variance data sets; they are counted as failures
  and the unconditional power is reported with the failure count.
- The normal-theory power for counts with 12 clusters per arm is 1.5 MCSE
  (t) and 3.1 MCSE (Wald) below the simulation; use the simulation for such
  designs.
- Not covered: weighted analyses of unequal clusters, a likelihood-ratio or
  score test, exact tests (Fisher, permutation) on the summaries, a negative
  binomial reading, and the cluster size or the number of clusters as the
  outcome of a search.

## Verification evidence

`tests/test_design_cluster_response_power.py` (21 tests; no roadmap fixture
states numbers for this area):

- Count closed forms against quadrature: relative differences 2.2e-15 (mean),
  1.9e-14 (between) and 1.6e-14 (variance) for `eta` 0.2, `tau` 0.6, `m` 8.
  Binary quadrature against a 4000-interval trapezoid sum over `u` agrees to
  1e-8 (relative) for `(eta, tau, m)` = (-0.5, 0.7, 12), (1.2, 1.5, 3) and
  (0, 0.2, 40); the 16-node and 80-node variances differ by 1.7e-8.
- Exact enumeration of the 32 outcome vectors of 5 binary readings (`eta`
  -0.3, `tau` 0.8): mean, variance and the six probabilities of the total
  (0.1145677, 0.2251281, 0.2605995, 0.2191704, 0.1333494, 0.0471849) equal
  the quadrature values to 1e-9; the variance recomputed from the pmf of the
  total agrees to 1e-8 for binary clusters of 6 and count clusters of 3.
  With `tau = 0` the summary is the plain binomial or Poisson rate to 1e-12.
- Samplers: 40000 draws of a binomial `(7, 0.3)` and a Poisson 3.5 have cell
  frequencies within four standard errors; 20000 draws of a binomial
  `(900, 0.37)` and a Poisson 250 have mean and variance within four
  standard errors.
- Power formulas equal their recomputation (`NormalDist`, `t_test_power`,
  `cluster_treatment_power` at the delta-method inputs) to 1e-12; power is
  0.05 at no effect and unchanged when the arms swap.
- Simulation (1500 data sets, 15 clusters per arm, seed 11), binary `b0`
  -0.5, `b1` 0.8, `tau` 0.7, `m` 12: summary means 0.38928 and 0.56628
  against 0.38920 and 0.56714, variances 0.040210 and 0.042826 against
  0.040809 and 0.042639 (standard errors 0.00033 and 0.00035), arm difference
  0.17700 (MCSE 0.00196) against 0.17793. Count `b0` 0.2, `b1` 0.5, `tau`
  0.6, `m` 8: means 1.4535 and 2.4222 against 1.4623 and 2.4109, variances
  1.0553 and 2.8993 against 1.1094 and 2.8201 (standard errors 0.0193 and
  0.0662), difference 0.9687 (0.0135) against 0.9486.
- Power against the normal-theory value (1500 data sets): binary t 0.6340
  (MCSE 0.0124) against 0.6343, Wald 0.6660 against 0.6648; binary `m` 30,
  `a` 20 t 0.8167 (0.0100) against 0.8065; count `b1` 0.25, `m` 8, `a` 40 t
  0.3400 (0.0122) against 0.3342, Wald 0.3513 against 0.3412.
- Size (3000 data sets, 20 clusters per arm, no effect): t test 0.0517 (MCSE
  0.0040) for binary readings and 0.0487 (0.0039) for counts, both within
  3.5 MCSE of 0.05; the Wald test with 8 clusters per arm rejects 0.0660
  (0.0045), above 0.05 by 3.5 MCSE.
- Gaussian limit: the normal-theory t power and `gaussian_limit_power` differ
  by 9.9e-4, 2.5e-4, 6.2e-5 and 1.5e-5 (binary) and 4.4e-3, 1.1e-3, 2.7e-4
  and 6.7e-5 (count) for `tau` 0.2, 0.1, 0.05, 0.025 with `m = 4 / tau^2`
  and `b1 = 0.7 tau`; the ratios of successive gaps are 4.0 to 4.1. The
  simulation with `tau` 0.05, `m` 1600, `b1` 0.035 gives 0.2500 (MCSE
  0.0112) against 0.2521 (binary) and 0.3813 (0.0125) against 0.3933
  (count).
- Same seed gives equal results; 20 data sets with all-zero summaries are 20
  failures and no rejection.
