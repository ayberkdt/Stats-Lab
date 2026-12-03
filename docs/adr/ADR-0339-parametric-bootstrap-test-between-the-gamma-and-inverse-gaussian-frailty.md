# ADR-0339: A parametric bootstrap test between the gamma and the inverse Gaussian frailty laws

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0330 fitted a Weibull model with a shared inverse Gaussian frailty beside the
gamma frailty of ADR-0284 and compared the two by their maximized
log-likelihoods, saying that the difference is descriptive: the two laws have
mean one and variance `theta`, so the models have the same number of parameters,
are not nested, and the usual chi-square law of a likelihood ratio does not
apply. A user who sees a log-likelihood difference of 0.15 cannot tell whether it
is within what a gamma frailty produces by chance.

No source was read for this change. The construction is the classical parametric
bootstrap (not read): the statistic of the data is compared with the statistics
of data sets simulated from the fitted null model and refitted in the same way.
The statistic, the rule for replicates whose refit fails, the simulator (by
inversion of the conditional survival, with the classical transformation with
multiple roots for the inverse Gaussian law, not read), the canonical ordering
and the level study are derived here and checked by independent routes in the
tests. No published test between non-nested models was read, so none is
implemented or named.

## Decision

1. **A new module `measurement.oot_frailty_law_bootstrap` (layer 5)**, standard
   library only, that imports `measurement.oot_frailty_imperfect`,
   `measurement.oot_frailty_inverse_gaussian` and
   `measurement.oot_interval_brownian` without changing them:
   - `frailty_law_bootstrap_test`, `FrailtyLawTest` and `FrailtyLawDirection`:
     the test in both directions [EQ-MEAS-TRC-140];
   - `bootstrap_p_value`: the p-value with the failure rule [EQ-MEAS-TRC-141];
   - `draw_frailty` and `simulate_frailty_groups`: the simulator
     [EQ-MEAS-TRC-142];
   - `frailty_law_level_study` and `FrailtyLawStudy`: the repeated procedure on
     data from one law [EQ-MEAS-TRC-143].
2. **The statistic is `D = l_IG - l_gamma` and there are two tests.** For the
   null "gamma" the fitted gamma model simulates `B` data sets, both laws are
   refitted to each, and `p = (1 + #{D_b >= D}) / (B + 1)`. For the null "inverse
   Gaussian" the roles are swapped (statistic `-D`, simulation from the inverse
   Gaussian fit). The two results are reported side by side and the notes say
   that both can reject, both can fail to reject, or one can reject, and that a
   null that is not rejected is not shown to be true.
3. **A replicate whose refit fails counts as an exceedance.** A failure is an
   error of either fit, a non-finite log-likelihood, or a fit that reports
   `converged = False`; such replicates are counted (`n_failed`) and enter the
   p-value as if their statistic were at least the observed one, so the rule is
   conservative, and the value without them is reported beside it. Ties count as
   exceedances. A boundary fit (`theta = 0`) is not a failure: the two laws then
   coincide, `D = 0`, and the p-value is near one.
4. **The structure of the data is kept.** The simulator copies the groups, the
   common check grid and the censoring: a record right censored at `c` is
   simulated with the horizon `c`, every other record with the last check. Exact
   times are refused. The records are put in a canonical order before the fits and
   the simulation, so that the same seed gives the same result for any order of
   the groups and records.
5. **`B` is at least 19.** A smaller `B` cannot give a p-value below 0.05. The
   limit is 100000.
6. **A simulator was written.** The repository has a simulator of
   replacement cycles but none of interval records with a shared frailty, so
   `draw_frailty` and `simulate_frailty_groups` were written: the crossing time
   is `eta (E / Z)^(1 / beta)` with `E` standard exponential, turned into the
   interval of the grid that contains it.

## Consequences

- Each replicate fits two models and costs about 0.2 to 0.35 s for 6 to 10 groups
  of 3 records on Python 3.12 on this machine, so `B = 99` costs one to two
  minutes per direction for such a data set, and larger data sets are slower.
- The size of the test is measured, not proved. In the scratch study (10 groups
  of 3 records on the checks 1 to 4, `eta = 2`, `beta = 1.8`, `B = 39`,
  `alpha = 0.1`, 60 data sets per truth, nominal standard error 0.039) the gamma
  null was rejected in 8 of 60 (0.133) and 3 of 60 (0.050) data sets from a gamma
  frailty with `theta` = 1 and 3, and the inverse Gaussian null in 2 of 60 (0.033)
  and 1 of 60 (0.017) data sets from an inverse Gaussian frailty. The rates at
  `theta = 3` are below the level, which fits the conservative failure rule: 24.3
  % of the replicates failed for gamma data at `theta = 3` (7.7 % at `theta` = 1)
  and 3.7 % and 7.8 % for inverse Gaussian data.
- The power against the other law is low at these sizes. The gamma null was
  rejected in 8 of 60 and 12 of 60 data sets from an inverse Gaussian frailty with
  `theta` = 1 and 3 (0.133 and 0.200), and the inverse Gaussian null in 8 of 60 and 3
  of 60 data sets from a gamma frailty. Both nulls were never rejected together in
  the 240 data sets. A user who needs to tell the laws apart needs many more
  groups; the small variance case is hopeless because the two laws agree to first
  order in `theta`.
- The p-value is for the fitted null model, whose parameters are estimated; with
  few groups a boundary fit makes every replicate have `D_b = 0` and the p-value
  one.
- The windows of the level and power checks in the tests are regression guards
  (the tests run 2 data sets with `B = 3` and 4 data sets per law without
  bootstrap); they can fail only for a gross error. The size and power above
  come from the scratch study, reproduced by calling `frailty_law_level_study`
  with the stated settings and the seeds 7001, 7002 and 7003.
- Not provided: a test between the frailty laws that is not a parametric
  bootstrap, a test among more than two laws, a data set with exact times or
  with different check grids for different records, and a test that accounts for
  the estimation of the null parameters (such as a double bootstrap).

## Verification evidence

`tests/test_measurement_oot_frailty_law_bootstrap.py` (no roadmap fixture; oracles
recomputed in the tests; 21 tests):

- p-value: the hand count of 5 against 1, 2, 5, 7, 3 is 3 / 6 (a tie and 7
  exceed) and 5 / 8 with two failures; the bounds are 1 / 20 and 1; for 4000
  exchangeable normal draws with `B = 19` (`random.Random(2468)`) the mean is
  0.52584 against the exact 0.525 and the rate of `p <= 0.1` is 0.09375 against 2
  / 20, within four standard errors (a missing `+ 1` in the numerator moves it to
  3 / 20 and fails).
- Failure rule: with replicates 2 and 11 failing, three at `D_b = 2`, one tie at
  1 and thirteen at 0.5, the gamma null has `p = 7 / 20` (5 / 18 without the
  failures) and the inverse Gaussian null 17 / 20 (15 / 18), the sign convention
  included; a real failure (all records right censored) returns `None` from the
  refit helper.
- Sampler: with 30000 draws the mean and variance of both laws at `theta` = 0.3
  and 2 are within 1.9 and 1.7 Monte Carlo standard errors of 1 and `theta`; the
  chi-square statistics on 20 equiprobable cells of the closed-form distribution
  functions are 17.43, 14.85 (gamma) and 24.34, 23.17 (inverse Gaussian), with
  survival probabilities 0.561, 0.732, 0.183 and 0.230. For 12000 groups of two
  records at `theta = 1.5` the cell frequencies are within five standard errors of
  the Laplace-transform values and the frequency of both records in the first cell
  is 0.0884 (gamma) and 0.0775 (inverse Gaussian) against 0.0857 and 0.0796 shared
  and 0.0451 and 0.0465 without sharing. A record censored at 2 keeps its horizon.
- Determinism and order: the same seed gives equal replicates, another seed does
  not, the two directions use different streams, and permuted groups and records
  give identical simulated data and identical canonical data.
- Public run (6 groups of 3 records on the checks 2 and 4, gamma truth, `B = 19`,
  seed 4): `D = 0.1463`, the gamma null has `p = 0.20` (2 exceedances, 1 failed)
  and the inverse Gaussian null `p = 0.95` (15 exceedances, 3 failed); `D` equals
  the difference of `compare_frailty_laws` within 1e-8 and every p-value equals the
  formula applied to its stored replicates.
- Refusals: `B` of 18, 0, negative, boolean, non-integer and 100001, NaN and
  infinite check times and parameters, unsorted checks, empty groups, off-grid
  and exact records.
- Mutation checks run by hand (not kept): dropping the `+ 1`, swapping the sign
  of the statistic of the inverse Gaussian null, a wrong selection probability in
  the inverse Gaussian transformation, a strict inequality and a frailty fixed at
  one each fail at least one test.
