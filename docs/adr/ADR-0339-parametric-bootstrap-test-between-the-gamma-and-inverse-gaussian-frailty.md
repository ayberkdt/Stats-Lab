# ADR-0339: A parametric bootstrap test between the gamma and the inverse Gaussian frailty laws

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

ADR-0330 fitted a Weibull model with a shared inverse Gaussian frailty beside the
gamma frailty of ADR-0284 and compared the two by their maximized
log-likelihoods, saying that the difference is descriptive: the two laws have
mean one and variance `theta`, so the models have the same number of parameters,
are not nested, and the usual chi-square law of a likelihood ratio does not
apply. A user who sees a log-likelihood difference of 0.15 cannot tell whether
it is within what a gamma frailty produces by chance.

No source was read for this change. The construction is the classical parametric
bootstrap (not read): the statistic of the data is compared with the statistics
of data sets simulated from the fitted null model and refitted in the same way.
The statistic, the rule for replicates whose refit fails, the simulator (by
inversion of the conditional survival, with a transformation with two roots
for the inverse Gaussian law whose selection probability is derived here from
the Jacobian), the canonical ordering and the level study are derived here and checked by independent routes in the
tests. No published test between non-nested models was read, so none is
implemented or named.

## Decision

1. **A new module `measurement.traceability.oot_frailty_law_bootstrap` (layer 5)**, standard
   library only, that imports `measurement.traceability.oot_frailty_imperfect`,
   `measurement.traceability.oot_frailty_inverse_gaussian` and
   `measurement.traceability.oot_interval_brownian` without changing them:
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
   p-value as if their statistic were at least the observed one, so within a
   direction the p-value is never smaller than with them dropped, which is also
   reported. Ties count as exceedances. In practice most failures are not
   numerical breakdowns but inverse Gaussian fits at the edge `theta = 1e3` of
   the search range (a review of 150 gamma data sets with `theta = 3` found 42
   with such a fit and no other kind of failure; the gamma fit never reported
   `converged = False`), so at a large `theta` with few groups the failure rule,
   not the data, often decides the outcome: on 4 of 6 gamma data sets with
   `theta = 3` and `B = 39` both directions had at least 4 failures and no
   rejection at 0.1 was possible. Each direction therefore reports the smallest
   p-value its failures allow, `(1 + n_failed) / (B + 1)`, and a note is added
   when it exceeds 0.1. If a fit to the **observed** records does not report
   convergence (typically the same edge), no direction is computed (p-values
   NaN, `computed = False`, a note names the edge) instead of simulating from
   the edge point, which is not a fitted model. A boundary fit (`theta = 0`)
   is not a failure: with both laws at the boundary `D = 0`, the replicates are
   simulated without frailty, many refits are again at the boundary (ties) but
   not all (8 of 19 replicates were non-zero in a review example), so the
   p-value is large and not necessarily one.
4. **The structure of the data is kept.** The simulator copies the groups, the
   common check grid and the censoring: a record right censored at `c` is
   simulated with the horizon `c`, every other record with the last check. A
   finite interval must be one cell `(c_(k-1), c_k]` of the grid (an interval
   over several checks means missed checks, a schedule the simulator cannot
   reproduce, so it is refused), and exact times are refused. The records are
   put in a canonical order before the fits and the simulation, so that the same
   seed gives the same result for any order of the groups and records.
5. **`B` is at least 19.** A smaller `B` cannot give a p-value below 0.05. The
   limit is 100000.
6. **A simulator was written.** The repository has a simulator of
   replacement cycles but none of interval records with a shared frailty, so
   `draw_frailty` and `simulate_frailty_groups` were written: the crossing time
   is `eta (E / Z)^(1 / beta)` with `E` standard exponential, turned into the
   interval of the grid that contains it. The inverse Gaussian draw is a
   transformation with two roots derived here (the module docstring gives the
   Jacobian argument). `engineering.aerospace.health_monitoring.sample_inverse_gaussian`
   exists but is not reused: `engineering.aerospace` is a higher layer than `measurement`
   and it subtracts nearly equal numbers, which loses digits. A first form of the
   root, `(theta / 2) sqrt(nu^2 + 4 nu / theta)`, overflowed to a zero frailty in
   60 of 2000 draws at `theta = 1e-307`; the product form is used and tested.

## Consequences

- Each replicate fits two models and costs about 0.15 to 0.3 s for 6 to 10 groups
  of 3 or 4 records on Python 3.12 (a review measured 0.15 s for 10 groups of 4;
  a replicate with a fit at the edge costs more), so `B = 99` costs about 15 to
  30 s per direction and `B = 199` about one minute for such a data set. A full
  `B = 19` run took 6.7 s on 5 groups of 3 and 13.4 s on a data set with edge
  fits in the review.
- The size of the test is measured, not proved. In the scratch study (10 groups
  of 3 records on the checks 1 to 4, `eta = 2`, `beta = 1.8`, `B = 39`,
  `alpha = 0.1`, 60 data sets per truth, nominal standard error 0.039) the gamma
  null was rejected in 8 of 60 (0.133) and 3 of 60 (0.050) data sets from a gamma
  frailty with `theta` = 1 and 3, and the inverse Gaussian null in 2 of 60 (0.033)
  and 1 of 60 (0.017) data sets from an inverse Gaussian frailty. Only the last
  rate is clearly below 0.1 (exact binomial `P(X <= 1 | 0.1) = 0.014`); the
  others are within the Monte Carlo error of 0.1, and the 0.133 for gamma data at
  `theta = 1` is above it. The share of failed replicates (over both directions)
  was 7.7 % and 24.3 % for gamma data at `theta` = 1 and 3 and 3.7 % and 7.8 %
  for inverse Gaussian data. The study did not record the rates with the failed
  replicates dropped, so how much of the low rates and of the low power comes
  from the failure rule was not measured; the failures at `theta = 3` were mostly
  inverse Gaussian fits at the edge `theta = 1e3` (see decision 3).
- The power against the other law was at most 0.20 in the study as run: the
  gamma null was rejected in 8 of 60 and 12 of 60 data sets from an inverse
  Gaussian frailty with `theta` = 1 and 3, and the inverse Gaussian null in 8
  of 60 and 3 of 60 data sets from a gamma frailty. Under the current rule
  (below) the first two become 7 of 60 and 9 of 60 (0.150), so the power is at
  most 0.15. Both nulls were never rejected together in
  the 240 data sets. At `theta = 3` the failure rule alone removed the
  possibility of a rejection in most gamma data sets of a small review sample, so
  low power at this size is not evidence about the size of data needed, and no
  larger design was run. With a small variance the two laws agree to first order
  in `theta`, so the records cannot be expected to tell them apart.
- The p-value is for the fitted null model, whose parameters are estimated; with
  few groups a boundary fit of both laws gives `D = 0` and a large p-value, not
  necessarily one.
- What the tests do not show: they run the level-study code on 2 data sets with
  `B = 3` for consistency of its counts (no window with two data sets could
  fail, so no size is claimed) and check its rates, means and counts exactly
  against stubbed p-values. The power check of the task is **not** met by a
  bootstrap: the test compares the mean of `D` over 4 data sets per law
  (inverse Gaussian against gamma data with `theta = 3`) with its standard
  error, which is an orientation check of the statistic and the sampler, not a
  power check of the test. The size and power above come from a scratch run of
  `frailty_law_level_study` (settings above, seeds 7001, 7002 and 7003; the
  template of that run used the records `(0, 4]`, which only supplied the
  horizon, and the simulated data are identical with the one-cell template now
  required). They were measured with the code of c6d4cf13, before the rule that
  an observed fit without convergence is not computed, and the current function
  does not reproduce them for all cells: data sets whose observed inverse
  Gaussian fit is at the edge `theta = 1e3` are now not computed and count as
  not rejected, 0, 15, 2 and 6 of 60 for gamma `theta` = 1 and 3 and inverse
  Gaussian `theta` = 1 and 3 (the gamma fit converged in all 240). An independent
  review re-evaluated those 23 data sets with the old code on the same seeds,
  assuming that the converged data sets are unchanged (the only change on that
  path is the form of the root of the draw, about 4e-16): the size rates and
  both gamma-truth cells are unchanged and the gamma-null power on inverse
  Gaussian data is 7 of 60 and 9 of 60. The study was not re-run. Counting a
  data set that is not computed as not rejected lowers both the size and the
  power estimates (at gamma `theta = 3`, 15 of 60 data sets can never reject);
  only a fit that raises leaves a data set out of the study.
- Not provided: a test between the frailty laws that is not a parametric
  bootstrap, a test among more than two laws, a data set with exact times or
  with different check grids for different records, and a test that accounts for
  the estimation of the null parameters (such as a double bootstrap).

## Verification evidence

`tests/test_measurement_oot_frailty_law_bootstrap.py` (no roadmap fixture; oracles
recomputed in the tests; 25 tests):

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
  and exact records, intervals over several checks (`(0, 4]`, `(1, 3]` on the
  checks 1 to 4) and a level study in which every data set fails.
- Edge fit: the first data set of `random.Random(555)` (10 groups of 3 records,
  gamma frailty, `theta = 3`) has an inverse Gaussian fit at `theta = 999.996`
  with `converged = False`; both directions are then not computed, nothing is
  simulated, and a note names the edge. A tiny variance (`theta = 1e-307`) gives
  2000 positive draws. A stubbed run reports the note on failures that forbid a
  rejection (smallest p-value 0.300).
- Mutation checks run by hand (not kept): dropping the `+ 1`, swapping the sign
  of the statistic of the inverse Gaussian null, a wrong selection probability in
  the inverse Gaussian transformation, a strict inequality and a frailty fixed at
  one each fail at least one test.
