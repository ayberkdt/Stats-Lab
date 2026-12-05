# ADR-0380: Calibration of the uncertainty reported by adaptive importance sampling

- Status: Accepted (a benchmark, its stored results and tests; no library code changed)
- Date: 2026-12-04

## Context

`engineering.reliability.cross_entropy_importance_sampling` (EQ-REL-CE-001 to 004),
`engineering.reliability.improved_cross_entropy` (EQ-REL-ICE-001 to 005) and
`engineering.reliability.sequential_importance_sampling` (EQ-REL-SIS-001 to 004) estimate a
small failure probability and report a standard error. The first two also
report Kish effective sample sizes (of all weights and of the failure weights)
and flags (`weights_degenerate`, `weights_heavy_tailed`,
`multiple_failure_regions_suspected`, `converged`) and emit a `UserWarning`
when a diagnostic trips. Unit tests check the arithmetic and a few
accuracy statements in the docstrings. Nothing measured whether
`estimate +/- 2 SE` from these routines covers the exact probability as often
as it claims, whether the reported standard error matches the spread of the
estimates, or whether the effective sizes and flags warn when the interval is
wrong. The docstring of `sequential_importance_sampling` already says its
heuristic c.o.v. "typically understates the scatter between independent runs"
(from 60 runs per case in one review); the docstrings of the cross-entropy
routines say the c.o.v. understates the error when the weights are
heavy-tailed. Those are statements to check, with exact targets and a stated
rule.

The stochastic calibration suite (ADR-0351), the sequential stopping benchmark
(ADR-0360), the trace and log-determinant benchmark (ADR-0363) and the MCMC and
multilevel benchmark (ADR-0368) set the pattern: a protocol written before the
recorded run, disjoint development and validation seeds, a digest of literals,
stored per-replicate columns and a fast test that recomputes every figure from
them. Their protocols, digests and results are not touched here.

No source was read for this change. Every formula the benchmark uses exists in
the registry already; no equation is added. The closed forms of the
failure probabilities are classical (normal tail, product of independent tails)
and are recomputed in the test by a quadrature that does not use `erfc`.

## Decision

1. **`benchmarks/adaptive_importance_calibration.py`** (standalone; not part of
   the installed package). Its docstring is the protocol. 29 units numbered 0
   to 28 for the seed formula `base + 10000 c + i`, bases 12000000 for
   development and 16000000 for validation (`assert_disjoint_partitions`
   refuses an overlap), `M = 400` replicates each, replicate `i` calls the
   estimator once with the integer seed:
   - Problems in two-dimensional standard-normal space (a `ModelLimitState`
     with `g <= 0` as failure): `tail-b2` to `tail-b5`, `g = beta - (u1 +
     u2)/sqrt(2)`, probability `Phi(-beta)` (2.275e-2, 1.350e-3, 3.167e-5,
     2.867e-7); `corner`, `g = max(2.5 - u1, 3 - u2)`, probability
     `Phi(-2.5) Phi(-3)` = 8.38e-6; `twobranch`, `g = 3 - |u1|`, probability
     `2 Phi(-3)` = 2.70e-3. A one-dimensional `P(Z > 4)` (3.167e-5) for the
     fixed-proposal control.
   - Calibration rows (23): `ce` (default mean-shift cross-entropy) and `ice`
     (improved cross-entropy, single Gaussian) with 200 and 1000 samples per
     level on the four tails (16 units), `sis` with 1000 samples per level on
     the four tails (4), and `ce`, `ice`, `sis` on the corner at 1000 (3).
     All other options are library defaults.
   - Negative controls (4), each built so that the reported uncertainty should
     be wrong: `nc-ce-unguarded-b4` (`cross_entropy_importance_sampling` with
     `adapt_covariance=True` and `covariance_floor=None`, the adapted
     covariance without the guard that keeps the weights of finite variance,
     on `tail-b4`); `nc-ce-twobranch` and `nc-ice-twobranch` (a single
     Gaussian proposal for two failure regions); `nc-fixed-narrow`
     (`uq.monte_carlo.estimate_importance_sampling` of `P(Z > 4)` with the fixed
     proposal `N(4, 0.5^2)`, 2000 draws; a proposal variance below 1/2 gives
     weights of infinite variance).
   - Report-only rows (2), outside the calibration count: `ice-mixture2` on
     the two-branch problem (`family="mixture"`, `components=2`) and `sis` on
     the two-branch problem.
   - Recorded per row: coverage with its Wilson interval and verdict; misses
     on each side; the mean relative error and its size in standard errors of
     the mean; the median estimate over the truth; the empirical standard
     deviation, the mean and the median reported standard error and their
     ratios to the standard deviation; the relative standard error of the
     standard deviation `sqrt((kurtosis - 1) / (4 M))` (a guide that assumes a
     finite fourth moment); quantiles of both Kish effective sizes; shares of
     the degeneracy flag, the multiple-region flag, unconverged runs and runs
     that warned; the median model evaluations; and the split of the
     replicates by failure-weight effective size at the threshold 30 (a
     convention chosen here), with the hits on each side.
2. **Rule and power.** The nominal level of `estimate +/- 2 SE` is 0.9545. A
   row's verdict is `below 0.9545` when the Wilson upper limit of the
   coverage is below it. A replicate whose standard error is not finite, or in
   which the library raised `ValueError`, counts as a miss and is counted
   separately; an unconverged run is kept. `power_of_rule(400, p)` gives the
   exact binomial probability that the rule refutes: 0.0285 at a true coverage
   of 0.9545, 0.754 at 0.9245, 0.981 at 0.9045, above 0.9999 at 0.8545, and
   (from the same function, in this record only) 0.528 at 0.9325 and 0.606 at
   0.93. With 23 calibration rows the expected number of refutations by chance
   is 23 x 0.0285 = 0.66 and the probability of at least one is 0.49 (the rows
   use disjoint seeds).
3. **Order of work.** The protocol (the benchmark file) was committed as
   `d2655fc8` (2026-12-04T14:54:57+03:00, 11:54:57Z) before any recorded run.
   Before that commit, two smoke runs on development seeds were made and not
   recorded (all units at 2 percent of the replicates in one process, 70 s,
   and three units at 5 percent with and without `--workers`, to check that
   the records do not depend on the number of workers); the `--workers` option
   and the usage text were added after the first of them and before the
   commit, and an import-order fix and a usage-line edit (file modified
   about 11:52:31Z) came after both smoke runs; the digest was unchanged by
   them and only development seeds had been used. The development run (`--partition development --scale 0.25
   --workers 8`, 100 replicates per unit, development seeds) started at
   11:55:11Z, 14 s after the commit, and finished at 11:59:12Z (235.7 s inside
   the script, 241.7 s by the shell clock), stored as the development summary.
   The validation run was started once, at 11:59:22Z, and finished at
   12:15:53Z (`total_wall_time_s` 982.0 s, shell clock 16 min 30.8 s, 8
   worker processes); the sum of the unit wall times is 981.3 s. Nothing in
   the protocol changed after the development run: `git diff d2655fc8` on the
   benchmark file is empty and its SHA-256 is the same as that of the committed
   blob (`2553a7b5...`). The same run takes about 55 minutes in one process
   (the smoke run at 2 percent gave 3.3e3 s when scaled; not recorded).
4. **Stored results**:
   `benchmarks/results/adaptive-importance-calibration-validation-summary.json`,
   `...-validation-replicates.json` (per replicate: estimate, standard error,
   both effective sizes, the flags, convergence, warning count, evaluations and
   the failure indicator, for every unit) and
   `...-development-summary.json`. The protocol digest in all three is
   `4f5879bd5d407400d89f0265dc4af00a5f1189d842d8e00be87fb87e5c005018`. They are
   registered as `CALIB-AI-01` in the oracle registry (ADR-0364).
5. **Test.** `tests/test_adaptive_importance_calibration.py` checks the digest
   against a payload written in the test, the seed formula, the power figures
   (an exact binomial sum, the edges 0 and 1, the chance figures 0.66 and
   0.49), the closed forms against a Simpson quadrature of the density, the
   limit states against the stated failure sets on grids, the fixed-proposal
   record against a replay by hand of the first draws of a generator, library
   records against direct library calls, determinism in the seed, that one
   process and two give identical records, a hand-computed summary of six
   synthetic records (hits, both kinds of miss, the ratios, the kurtosis term,
   quantiles, flag shares and the split) and of a set with a failed replicate,
   and, for the stored files, every hit count, coverage, Wilson limit,
   verdict, miss count, error, ratio, quantile, flag share and split count
   recomputed from the columns, structural facts about the columns, and the
   rerun of eight replicates of six units from their seeds (a first version
   of the test reran six replicates of four units). No test asserts an expected
   outcome of a calibration row.
6. **No library code changed.** No defect in the library was demonstrated by a
   failing test; the findings below are properties of the estimators, not
   defects.

## Consequences

Recorded validation run (Python 3.12.1, Windows; the Wilson interval is 95
percent). Cross-entropy and improved cross-entropy on the four tails and the
corner (the bias column is the mean of `estimate / truth - 1` with its size in
standard errors of the mean in parentheses; the standard-error ratio is the
mean reported standard error over the empirical standard deviation, as the
protocol defines it; see the note on the root mean square below):

| unit | coverage | Wilson 95% | verdict | mean SE / SD | bias % (SE units) | failure ESS median |
|---|---|---|---|---|---|---|
| ce-n200-b2 | 0.953 | [0.927, 0.969] | consistent | 0.99 | +0.05 (0.1) | 59 |
| ce-n200-b3 | 0.932 | [0.904, 0.953] | below | 0.97 | -1.1 (-1.6) | 44 |
| ce-n200-b4 | 0.963 | [0.939, 0.977] | consistent | 1.08 | +0.3 (0.4) | 35 |
| ce-n200-b5 | 0.940 | [0.912, 0.959] | consistent | 1.00 | +0.7 (0.8) | 30 |
| ce-n1000-b2 | 0.943 | [0.915, 0.961] | consistent | 1.01 | -0.3 (-1.2) | 301 |
| ce-n1000-b3 | 0.955 | [0.930, 0.971] | consistent | 1.03 | -0.3 (-1.1) | 228 |
| ce-n1000-b4 | 0.940 | [0.912, 0.959] | consistent | 1.00 | -0.8 (-2.5) | 180 |
| ce-n1000-b5 | 0.945 | [0.918, 0.963] | consistent | 1.00 | -0.1 (-0.3) | 149 |
| ice-n200-b2 | 0.945 | [0.918, 0.963] | consistent | 1.00 | -0.6 (-1.2) | 77 |
| ice-n200-b3 | 0.963 | [0.939, 0.977] | consistent | 1.00 | +1.4 (2.5) | 58 |
| ice-n200-b4 | 0.968 | [0.945, 0.981] | consistent | 1.03 | +1.2 (1.9) | 46 |
| ice-n200-b5 | 0.963 | [0.939, 0.977] | consistent | 1.05 | +1.0 (1.4) | 38 |
| ice-n1000-b2 | 0.950 | [0.924, 0.967] | consistent | 1.01 | -0.1 (-0.7) | 400 |
| ice-n1000-b3 | 0.963 | [0.939, 0.977] | consistent | 1.07 | -0.1 (-0.3) | 302 |
| ice-n1000-b4 | 0.953 | [0.927, 0.969] | consistent | 1.00 | +0.0 (0.1) | 238 |
| ice-n1000-b5 | 0.938 | [0.909, 0.957] | consistent | 0.94 | -0.5 (-1.4) | 190 |
| ce-n1000-corner | 0.953 | [0.927, 0.969] | consistent | 0.99 | +1.4 (2.2) | 61 |
| ice-n1000-corner | 0.907 | [0.875, 0.932] | below | 0.96 | +7.1 (14.7) | 117 |

Sequential importance sampling (no effective size is reported):

| unit | coverage | Wilson 95% | verdict | mean SE / SD | median SE / SD | misses: estimate below / above truth |
|---|---|---|---|---|---|---|
| sis-n1000-b2 | 0.930 | [0.901, 0.951] | below | 0.91 | 0.90 | 20 / 8 |
| sis-n1000-b3 | 0.928 | [0.898, 0.949] | below | 0.94 | 0.91 | 29 / 0 |
| sis-n1000-b4 | 0.870 | [0.833, 0.899] | below | 0.84 | 0.78 | 52 / 0 |
| sis-n1000-b5 | 0.812 | [0.771, 0.848] | below | 0.76 | 0.70 | 75 / 0 |
| sis-n1000-corner | 0.885 | [0.850, 0.913] | below | 0.86 | 0.79 | 46 / 0 |

Negative controls and report-only rows:

| unit | role | coverage | Wilson 95% | verdict | mean SE / SD | bias % (SE units) | flags and warnings |
|---|---|---|---|---|---|---|---|
| nc-ce-unguarded-b4 | negative control | 0.073 | [0.051, 0.102] | below | 0.08 | -83 (-47) | degenerate flag 1.00, warned 1.00, unconverged 0.72 |
| nc-ce-twobranch | negative control | 0.683 | [0.635, 0.726] | below | 0.75 | -6.9 (-2.1) | multiple-region flag 1.00, degenerate 0.81, warned 1.00 |
| nc-ice-twobranch | negative control | 0.933 | [0.904, 0.953] | below | 0.93 | +5.8 (10.3) | unconverged and warned 0.48 |
| nc-fixed-narrow | negative control | 0.968 | [0.945, 0.981] | consistent | 1.04 | -0.2 (-1.2) | all-weights ESS median 6.2 of 2000 |
| ro-ice-mixture2-twobranch | report only | 0.953 | [0.927, 0.969] | consistent | 0.96 | +0.2 (0.7) | none |
| ro-sis-twobranch | report only | 0.945 | [0.918, 0.963] | consistent | 0.99 | +1.3 (1.2) | not applicable |

- **Cross-entropy (default): no shortfall detected, one row refuted at the
  boundary.** Its 8 tail rows and the corner have coverage 0.932 to 0.963,
  standard-error ratios 0.97 to 1.08, and a mean error within 2.5 standard
  errors of zero (at most 1.4 percent). One row, `ce-n200-b3` (373 hits of 400,
  0.9325, upper limit 0.953), is refuted by the preregistered rule, exactly at
  the boundary count. The chance figure for one refutation among 23 rows is
  0.49, but the row is not simply dismissed: the guide example uses the same
  configuration with seeds 0 to 99 and gets 92 of 100, the development run
  95 of 100, and the three sets pooled after the fact (not part of the rule)
  give 560 of 600, Wilson [0.910, 0.951], also below 0.9545. This is a possible
  shortfall of about two points at `N = 200`, `beta = 3`; the rule detects a
  three-point shortfall (true coverage 0.9245) with probability 0.75 and a
  shortfall of 2.2 points (0.9325) with probability 0.53, so the rows that were not refuted do not exclude a shortfall
  of that size. The misses are mostly on one side: the truth lies above
  the upper limit (estimate too low) 12 to 24 times and below the lower limit 2
  to 7 times per 400 in the 9 cross-entropy rows, as expected for a right-skewed
  estimator with a symmetric interval.
- **Improved cross-entropy: no shortfall detected on the tails, refuted on the
  corner.**
  The 8 tail rows have coverage 0.938 to 0.968 and ratios 0.94 to 1.07, and none
  is refuted. On the corner the coverage is 0.9075 (refuted; power of the rule
  at a true coverage of 0.9 is 0.99), with 35 misses on the high side: the
  estimate is biased upward by 7.1 percent (14.7 standard errors of the mean).
  Exploratory split by convergence (not in the protocol): the 366 converged
  runs have bias +7.7 percent and 333 hits (0.91); the 34 unconverged runs,
  each with a `UserWarning`, +1.0 percent and 30 hits. The
  reported standard error itself is right (ratio 0.96); the interval is
  centred in the wrong place. The docstring of `improved_cross_entropy`
  describes a small upward bias of the stopping rule (1.004 times the exact
  value at `N = 1000` on a linear limit state); on this non-smooth failure
  region the bias is 7 percent at the same `N`. It is a finding, not a repair.
- **Sequential importance sampling understates its uncertainty, increasingly
  with rarity.** Coverage falls from 0.930 at `P_f = 2.3e-2` to 0.928, 0.870 and
  0.8125 at 1.4e-3, 3.2e-5 and 2.9e-7; the corner gives 0.885. All five rows are
  refuted (power of the rule at a true coverage of 0.9 is 0.99). The mean reported
  standard error is 0.91, 0.94, 0.84, 0.76 and 0.86 of the empirical standard
  deviation, the median 0.90, 0.91, 0.78, 0.70 and 0.79. The mean of the
  estimates is not far from the truth (+0.6 to +3.6 percent, within 1.7
  standard errors), but the distribution is right-skewed: the median of
  `estimate / truth` falls to 0.917 at the rarest level, the scatter is
  heavier-tailed than the reported c.o.v. describes, and the misses are on the
  low side (all of them at `beta` 3, 4, 5 and on the corner, 75 of 75 at the
  rarest level; 20 low and 8 high at `beta = 2`). The docstring of the route
  reports a related count (10 to 17 percent of estimates further than two
  reported c.o.v. from the exact value on the log scale, 60 runs per case);
  here 7.0, 7.3, 13.0 and 18.8 percent of the linear intervals `estimate +/- 2
  SE` miss. The two counts are for different intervals and are compared, not
  equated. The route returns no effective size and no flag, so the output gives
  no warning. The two-branch problem, report-only for this route, gives 0.945.
- **Mean versus root mean square of the standard error.** The protocol's
  ratio uses the mean reported standard error. Where the standard error varies
  between runs the mean lies below the root mean square (Jensen), and the
  convention of the performance-measure table cited in the protocol
  (Morris, White and Crowther, not read for this work) is the root mean square.
  Recomputed from the stored columns, root mean square SE / SD against mean SE /
  SD: sequential rows 0.92 vs 0.91, 0.98 vs 0.94, 0.91 vs 0.84, 0.87 vs 0.76
  and 0.94 vs 0.86 (corner); the cross-entropy and improved cross-entropy rows
  change by at most 0.01. The coverage findings are unaffected, and the
  shortfall of the sequential standard error is 0.87 to 0.98 of the spread on
  the root mean square scale, against 0.76 to 0.94 on the mean scale. The
  protocol ratio is kept as the recorded column.
- **Effective sizes.** The all-weights Kish size of cross-entropy at `N = 1000`
  has medians 24.9, 8.9, 4.6 and 3.0 from `tail-b2` to `tail-b5` while the
  coverage stays 0.94 to 0.955: for a rare event it does not measure the
  reliability of the interval (the docstring says so; this is the
  measurement). The failure-weight size (medians 301, 228, 180, 149) tracks the
  number of failure draws. Exploratory and post hoc: the threshold 30 is a
  convention of this record, and the split by it was applied to a few rows
  after the results were known, so it is not a finding about an estimator. Low
  group (below 30) against high group: `ce-n200-b5` 198 hits in 219 (0.904,
  Wilson [0.858, 0.936]) against 178 in 181 (0.983, [0.952, 0.994]);
  `ce-n200-b4` 40 in 45 (0.889, [0.765, 0.952]) against 345 in 355 (0.972);
  `ice-n200-b5` 8 in 11 (0.727, [0.434, 0.903]) against 377 in 389 (0.969).
  Those three rows have a lower coverage in the low group. The low groups of
  the other rows with any low run are small and all covered (`ce-n200-b3`
  4 of 4, `ice-n200-b3` 1 of 1, `ice-n200-b4` 4 of 4), and in `nc-ce-twobranch`
  the relation is the reverse (high group 0 of 58, low group 273 of 342).
  No general rule follows.
- **Negative controls.** The unguarded adapted covariance
  (`nc-ce-unguarded-b4`) has coverage 0.073 and a mean error of -83 percent: 287
  of 400 runs sampled no failure and return the estimate 0 with standard error
  0 (so the interval `[0, 0]` misses). Every run set `weights_degenerate` and
  warned, and 72 percent were unconverged: the library flags it. A single
  Gaussian for two regions (`nc-ce-twobranch`) has coverage 0.683 and every run
  set `multiple_failure_regions_suspected` and warned. The 52 converged runs
  locked on one branch (mean error -49.8 percent, 0 hits in 52); in the 58 runs
  with a failure-weight size of at least 30, none covers (0 of 58, Wilson
  upper limit 0.062): a healthy-looking effective size does not warn when a
  region is missed, while the flag `multiple_failure_regions_suspected` does
  (set in all 400 runs). The converged-run figures here and below are
  exploratory, not preregistered. `nc-ice-twobranch` has coverage 0.9325 and is flagged by the rule, but
  only just (upper limit 0.953; the rule refutes with probability 0.53 at that
  coverage): 47.7 percent of its runs are unconverged and warned. The
  refutation comes from the converged half: those runs are biased +10.6 percent
  with 192 hits in 209 (0.919), and the unconverged runs, +0.6 percent with 181
  in 191 (0.948), dilute it. It is a weak negative control. The fixed
  narrow proposal (`nc-fixed-narrow`, weights of infinite variance) is **not
  flagged**: coverage 0.968 (Wilson [0.945, 0.981]), ratio 1.04. At 2000 draws
  and `P = 3.2e-5` the median all-weights size is 6.2 and the heavy tail does
  not show in 400 replicates: not detected; the power of the rule against this
  fault was not measured, and the record does not support a statement that the interval is safe
  there (the normal interval for a weighted indicator with a handful of
  effective points). Three of the four controls are flagged by the coverage
  rule, one of them (`nc-ice-twobranch`) only marginally.
- **Mixture proposal, report only.** `ice-mixture2` on the two-branch problem
  has coverage 0.9525 and bias +0.2 percent: two components cover two regions,
  as the docstring advises; no shortfall is detected on this one problem.
- **Precision of the ratio.** The relative standard error of the empirical
  standard deviation is 0.032 to 0.038 for the rows of cross-entropy and
  improved cross-entropy and 0.063 at the rarest sequential row (heavier tail);
  the standard-error ratios above 0.97 and below 1.03 are therefore not
  distinguishable from 1.
- **Cost.** Median model evaluations per replicate on the tails: 600 to 1000
  (`ce`) and 600 to 1200 (`ice`) at `N = 200`; 3000 to 5000 (`ce`) and 3000 to
  6000 (`ice`) at `N = 1000`; 3.4e3 to 8.1e3 for `sis`; the improved cross-entropy at the corner needs
  2.3e4 (several unconverged runs run to the maximum number of levels). At the
  same `N`, the standard deviation of the improved estimator is 0.79 to 0.92
  that of cross-entropy on the four tails (`N = 1000`: 0.038, 0.045, 0.057,
  0.069 against 0.048, 0.057, 0.067, 0.075 of the truth), at 1.0, 1.33, 1.25
  and 1.2 times the evaluations.

Limits. Two-dimensional limit states with closed forms (linear, a corner, two
opposite half-lines) and probabilities from 2.3e-2 to 2.9e-7; no `1e-9` regime,
no higher dimension (the docstring of `improved_cross_entropy` reports stalls
at 50 dimensions), no near-tangent surface; sample sizes 200, 1000 and 2000 only;
one interval, `estimate +/- 2 SE` (no log-scale or one-sided interval, no
bootstrap); `line_sampling`, `subset_simulation`, `mixture_importance_sampling`
with found design points and the two-phase estimator are not covered; peak
memory and root-mean-square error are not stored columns (the error
`sqrt(bias^2 + sd^2)` and the interval width `4 SE` follow from the stored
ones); the multiplicity is the chance calculation above, without a correction
across the 29 rows (7 of 23 calibration rows are refuted against 0.66 expected
by chance; the probability of seven or more among 23 independent rows that
all have coverage 0.9545 is 2.5e-6; five of the seven are sequential importance
sampling rows, and among the 18 other calibration rows two are refuted against
0.51 expected, probability of two or more 0.092); the ESS threshold 30 is a
convention and the split by it post hoc; one machine and one Python version; wall times are for this
machine and run.

Errata and limits of the frozen protocol file (it is not edited):

1. `summarize_unit` raises `ValueError: math domain error` for a set of records
   whose usable estimates take two distinct values in equal proportion (the
   kurtosis is then exactly 1 and the computed value can round below 1; 48 of
   200 random pairs of records raised it, while records in unequal proportion,
   such as two of one value and one of another, do not). Not reachable at 400
   replicates; found while writing the test of a record set with a failed
   replicate, which uses three distinct estimates.
2. `run_replicate` catches every `ValueError` from the estimator call,
   including an unknown method name, and records it as a failed replicate. The
   stored `failed` count is 0 in all 29 rows, so no stored figure is affected;
   a test checks the 29 `(method, problem)` pairs against the protocol.
3. For cross-entropy a run without a failure draw reports a failure-weight
   effective size of 0, not `nan`; such runs fall into the low group of the
   split (309 of the 400 runs of `nc-ce-unguarded-b4` are in it).
4. The docstring says a validation run takes "about an hour in one process";
   that figure is an estimate from the smoke run, not a measured one-process
   run. The recorded run used 8 workers.
5. The machine shut down after the validation run had finished and its files
   were written (the stamp `finished_utc` reads 12:15:51Z and the file
   modification times 12:15:52 to 12:15:53Z) and while the tests and the notes were being
   completed. The stored files were complete and carry the digest; they were
   not rerun and nothing in them was changed.
6. The first version of this record said the test reruns eight replicates; the
   test then reran six replicates of four units. It now reruns eight
   replicates of six units, including one negative control and one corner
   unit.
7. The test of the failed-replicate record no longer treats an unknown method
   as a refused library call: erratum 2 is a recorded limit of the frozen
   protocol, not intended behaviour, and is not asserted.


## Verification evidence

Commands run at the repository root (base 88d0ac61) on Python 3.12.1
(Windows) unless stated.

- Smoke runs (development seeds, not recorded): `python
  benchmarks/adaptive_importance_calibration.py --partition development
  --scale 0.02 --out-dir <scratch>`: 70 s; `--scale 0.05 --only
  ce-n1000-b3 --only nc-ce-twobranch --only nc-fixed-narrow` with and without
  `--workers 8`: the summaries are identical apart from the wall time.
- Development run: `python benchmarks/adaptive_importance_calibration.py
  --partition development --scale 0.25 --workers 8`: 241.7 s by the shell
  clock, stored. Three calibration rows are below 0.9545 on the development
  seeds (`ice-n200-b2`, `sis-n1000-b5`, `sis-n1000-corner`); the harness and
  the cost were the object, no protocol number was changed.
- Validation run (once): `python benchmarks/adaptive_importance_calibration.py
  --partition validation --workers 8`: 982.0 s inside the script (16 min 30.8
  s by the shell clock); the digest in all stored files is
  `4f5879bd5d407400d89f0265dc4af00a5f1189d842d8e00be87fb87e5c005018`.
- `python tools/generate_oracle_registry.py --write`, then without a flag:
  exit 0. `CALIB-AI-01` is added to `tools/oracle_registry_metadata.py`; the
  test `test_fifteen_acceptance_fixtures_and_the_data_fixtures` enumerates the
  stored-data fixture IDs and gained `CALIB-AI-01`.
- `ruff check` and `ruff format --check` on the benchmark, the test and
  `tools/oracle_registry_metadata.py`: clean. `mypy --strict` on the benchmark
  (with `MYPYPATH=src`): no issues. No file under `src/` changed, so no
  signature snapshot, API reference or math reference was regenerated.
- `python -m pytest tests/test_adaptive_importance_calibration.py
  tests/test_oracle_registry.py tests/test_documentation_contract.py
  tests/test_architecture.py -q -p no:cacheprovider` (after the review
  fixes): 90 passed, 21 subtests passed in 598 s. The new test file has 22
  tests (about 30 s; 14 s of that is the start of two worker processes on
  Windows). A first run before the fixes (with `test_stability.py` and
  `test_release_evidence.py` added): 157 passed.
- Python 3.11.15, `-m unittest test_adaptive_importance_calibration`: 22 tests
  OK (earlier, with `test_oracle_registry`: 78 OK).
