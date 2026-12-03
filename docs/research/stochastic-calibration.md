# Stochastic calibration of Monte Carlo and quasi-Monte Carlo intervals

This report records one run of `benchmarks/stochastic_calibration.py` on the
validation seeds, under a protocol written at the top of that file. Its
numbers were fixed before the validation run; a disclosure paragraph was
added afterwards (see "Corrections to the harness"). The question for each case is narrow: when an estimator of
the library reports a 95 percent interval for a quantity whose true value is
known, how often does the interval contain it, and is the estimate unbiased
within its Monte Carlo standard error? Nothing here certifies a method in
general; each row describes one estimator, one sample size and one estimand.

## Protocol in brief

- Replicates: `M = 1000` per case on the validation seeds; 200 per case on
  the development seeds, which were used while the script was written.
  Replicate `i` of case `c` uses the integer seed `base + 10000 c + i` with
  `base = 1000000` (development) and `5000000` (validation); the blocks are
  disjoint and `assert_disjoint_partitions` refuses an overlap. The Wilson
  and Wald rare-event cases share one block, so they see the same data.
- Primary endpoint: empirical coverage of the nominal 0.95 interval. A case
  passes when the Wilson 95 percent interval of the empirical coverage
  contains 0.95 and the bias `mean(estimate) - target` is at most 4 MCSE in
  magnitude (`MCSE = sd(estimate) / sqrt(M)`). Two cases are negative
  controls whose expected outcome is failure.
- With `M = 1000` the binomial standard error of an ideal 0.95 coverage is
  0.0069, so the Wilson interval of an observed coverage is about 0.95 plus or
  minus 0.014: a true coverage of 0.93 can be told from 0.95 only barely, and
  a difference of 0.01 cannot. Each case is judged separately at the 95
  percent level without adjustment, so six calibration cases are expected to
  produce about 0.3 failures by chance alone.
- Peak memory is not measured. Wall times are for this machine and run.
- Protocol digest (SHA-256 of the case table, seed bases, block size, rule
  constants, replicate count, the declared pair of cases and the constants
  of the generators): `2872c5c5400bca3a5f3c69105fa5dcb294f023c3b7534059aa427b20b3dd2ee9`.
  See "Digests" below for the digest of the run as first recorded.

## Result (validation seeds, M = 1000)

Recorded 2026-12-03 (UTC 20:26, rerun after the harness fix), Python 3.12.1, Windows 11, AMD64, one
process. The sum of the case times is 40 s. Per-replicate outputs (seed,
estimate, reported standard error, limits, failure flag) are in
`benchmarks/results/stochastic-calibration-validation-replicates.json`
(about 0.76 MB); the summaries are in
`benchmarks/results/stochastic-calibration-validation-summary.json`.

| Case | n per replicate | Coverage | Wilson 95% of coverage | Bias / MCSE | Reported SE / empirical SD | Outcome |
|---|---|---|---|---|---|---|
| C1 mean of `U^8`, normal interval | 100 | 0.927 | [0.909, 0.942] | -0.67 | 0.993 | FAIL |
| C2 Pareto(3) mean, normal interval | 50 | 0.878 | [0.856, 0.897] | -0.61 | 1.028 | FAIL |
| C3 `p = 1e-3`, Wilson | 2000 | 0.947 | [0.931, 0.959] | -0.80 | 0.984 | pass |
| C3 `p = 1e-3`, Wald | 2000 | 0.864 | [0.841, 0.884] | -0.80 | 0.984 | detected (expected failure) |
| C4 `P(Z > 4)`, importance sampling | 2000 | 0.941 | [0.925, 0.954] | 0.69 | 0.982 | pass |
| C5 RQMC, smooth integrand | 64 x 10 | 0.957 | [0.943, 0.968] | 0.99 | 1.035 | pass |
| C5 RQMC, indicator integrand | 64 x 10 | 0.946 | [0.930, 0.958] | 0.47 | 0.976 | pass |
| C6 AR(1), rho 0.9, treated as IID | 200 | 0.333 | [0.304, 0.363] | -0.37 | 0.225 | detected (expected failure) |

Two calibration cases failed their preregistered rule. They are reported as
failures and were not rerun with other seeds or sizes.

- **C1 (skewed bounded integrand, n = 100).** Coverage 0.927 with the
  Wilson interval [0.909, 0.942], which excludes 0.95. The estimator is
  unbiased (bias -0.67 MCSE) and the root mean square of the reported
  standard error matches the empirical SD (ratio 0.993). The misses are
  one-sided: 59 intervals lie entirely below the target and 14 entirely
  above. Coverage by quartile of the reported standard error is 0.764 in the
  lowest quartile (committed replicate file, quartiles of 250 by reported
  standard error, ties in sample order; the field
  `coverage_lowest_se_quartile` of the summary). The replicates that miss are
  therefore those with a small sample SD and a small sample mean, as expected
  when the sample mean and sample SD are positively correlated under right
  skew. **The FAIL is fragile.** Independent simulation by the reviewer of
  this work (40000 replicates, own code and seeds, not rerun here) gives a
  true coverage of about 0.9355 (95% interval [0.9331, 0.9379]) for this
  case. For a true coverage of 0.9355 the preregistered rule fails at
  `M = 1000` with probability 0.544 (exact binomial sum over the Wilson
  verdict, computed for this report; 0.6611 and 0.4202 at the lower and upper ends of that
  interval), so about half of alternative seed sets would have passed C1.
  The shortfall is real but small, and a pass or a FAIL of C1 at `M = 1000`
  is close to a coin flip. The development run (200 replicates, coverage
  0.900) points the same way.
- **C2 (Pareto shape 3, n = 50).** Coverage 0.878, interval [0.856, 0.897].
  The misses are almost all on one side: 120 intervals lie below the target
  and 2 above, and the coverage in the lowest quartile of the reported
  standard error is 0.544. The reviewer's 40000-replicate simulation gives a
  true coverage of about 0.8804 (95% interval [0.8772, 0.8835]), at which the
  rule passes with probability 1.5e-9 (computed for this report), that is,
  it fails with probability above 1 - 1e-8. The standardized errors have SD 1.31. The
  analytic SD of the sample mean is 0.1225 and the empirical SD of the 1000
  replicate means is 0.115, but the fourth moment is infinite, so the
  empirical SD has no valid Monte Carlo standard error and the comparison is
  a figure, not a check; the same holds for the Monte Carlo standard error of
  the relative difference of the standard errors, which needs the variance
  of `se^2`. This is the undercoverage at small `n` that the protocol
  anticipated.

Cases that passed did so within the resolution of the design. C3 with
Wilson has coverage 0.947, against an exact coverage of 0.9474 obtained by
summing binomial probabilities. C5 and C4 are consistent with 0.95 but with a
band of plus or minus 0.014; they are not shown to be better than 0.93.

### Negative controls

- **C6, an AR(1) chain with rho 0.9 treated as IID.** Coverage 0.333, far
  below nominal. The empirical SD of the mean (0.304) agrees with the exact
  value 0.3008 from the closed sum of autocovariances; the IID formula
  reports 0.068, a ratio of 0.225, so the interval is about 4.4 times too
  short (the variance of the mean is 18.1 times the IID value at `n = 200`;
  19 is the limit for large `n`). The harness detects it by the coverage rule.
- **C3 with the Wald interval** on the same replicates as the Wilson case.
  Coverage 0.864 against an exact 0.8637. The Wald interval is the
  point `0` when no event is seen (probability 0.135 at `np = 2`), and that
  accounts for nearly all of its missing coverage (1 - 0.8637 = 0.136).

### Other measured quantities

The root mean square of the reported standard error (`sqrt(mean se^2)`)
against the empirical SD, with the Monte Carlo standard error of the
relative difference, is within two such standard
errors of zero for C1, C3, C4 and both RQMC cases (C2 is left out because
that standard error does not exist for it), and is -0.775 (standard
error 0.005) for C6. C5 smooth is 0.035 above (standard error 0.024). The
standard deviation of the standardized errors is 1.08 (C1), 1.31 (C2), 0.81
(C3, conditional on at least one event: the 135 replicates with zero events
have a reported standard error of 0 and are left out), 1.02 (C4), 1.11 and 1.14 (RQMC), 4.69 (C6). Mean interval widths and
failure counts (all zero) are in the summary file.

## Development run (200 replicates, seeds disjoint from the validation seeds)

| Case | Coverage | Wilson 95% | Outcome |
|---|---|---|---|
| C1 | 0.900 | [0.851, 0.934] | FAIL |
| C2 | 0.885 | [0.833, 0.922] | FAIL |
| C3 Wilson | 0.930 | [0.886, 0.958] | pass |
| C3 Wald | 0.880 | [0.828, 0.918] | detected |
| C4 | 0.960 | [0.923, 0.980] | pass |
| C5 smooth | 0.965 | [0.930, 0.983] | pass |
| C5 indicator | 0.925 | [0.880, 0.954] | pass |
| C6 | 0.365 | [0.301, 0.434] | detected |

The summary is in
`benchmarks/results/stochastic-calibration-development-summary.json`. A
200-replicate run has a Wilson half-width near 0.035 and cannot separate 0.93
from 0.95; it was used to find faults in the code, not to set any number.

## Corrections to the harness after the validation run

Protocol numbers (targets, sample sizes, estimators, nominal level, replicate
count, acceptance rule) were fixed before the validation run and were not
changed after a validation result was seen. The text of the protocol in the
script was extended afterwards by a paragraph headed "Disclosure". Two
corrections were made to the harness.

1. **Wald case number.** The first validation run gave the Wald case its own
   seed block, although the protocol says that it uses the same replicates as
   the Wilson case. The regression test that compares the two on identical
   counts failed. The case number of the Wald case was set to that of the
   Wilson case and the suite was run again on the validation seeds. Every
   other case reproduced its first result exactly; only the Wald row
   changed, from coverage 0.871 (interval [0.849, 0.890]) to 0.864 ([0.841,
   0.884]). Both fail the rule, so the verdict is the same. The case number
   is part of the hashed protocol, so the digest changed. The digest of the
   table before that correction was not recorded in a committed file (the
   summary of the first run, kept outside the repository, shows
   `65019e732d917c71b033d3e05aa40fab0872dd3f6677e02142a7def0bb38d923`).
   The comparison with the Wilson case is paired only from the second run.
2. **Digest coverage (harness fix, same seeds, sizes and estimators).** A
   review found that the digest hashed the sample sizes of the case table
   while the generators carried their own copies of those numbers, that the
   check of the seed blocks accepted two different cases with the same
   number, and that fewer than two successful replicates would have stopped
   the run before any file was written. The generators now read their sample
   sizes from the case table (and the table's sizes equal the old
   constants), the check refuses a duplicated number unless the pair is
   declared in `PAIRED_CASES`, and a case with fewer than two successful
   replicates is reported as a failure with its misses counted. The summary
   gained the fields `misses_below`, `misses_above`,
   `coverage_lowest_se_quartile` and `standardized_error_count`, and the key
   `mean_reported_se` was renamed `rms_reported_se`, which is what it
   always was. The digest now also covers the declared pair and four generator
   constants (RQMC randomizations, the rare-event probability, the AR(1)
   coefficient and the Pareto shape). It does not hash the normal quantile,
   the confidence level 0.95 (the generators do not read `nominal`), the
   importance-sampling proposal and threshold, the RQMC method name or the
   estimator code; the estimator code is pinned by the git commit.

### Digests

| Run | Digest |
|---|---|
| Table before the Wald case-number correction | `65019e732d917c71b033d3e05aa40fab0872dd3f6677e02142a7def0bb38d923` (first-run summary, not committed) |
| Recorded validation run as first committed (after the Wald correction) | `388aa8a3f49a69ff2edd4ecc51f09b0ef25120020bc76fba4d30a3dbad527015` |
| Current protocol, validation rerun after the harness fix | `2872c5c5400bca3a5f3c69105fa5dcb294f023c3b7534059aa427b20b3dd2ee9` |

The validation partition was rerun after the harness fix. The
`replicates_by_case` content (seeds, estimates, standard errors, limits and
failure flags of all 8000 replicates) is identical to the content committed
with the first record (Python equality of the parsed JSON; the files differ
in the stamp, which holds the digest and the finish time). The summary is
identical in every pre-existing field except wall time, and the added fields
are in the committed summary. The committed development summary was
regenerated after the validation run, with the current digest; it is not a
record of what was seen while developing.

## What this run does not cover

- Sequential stopping, confidence sequences, self-normalized importance
  sampling and adaptive proposals, weight diagnostics (effective sample
  size, maximum weight), subset simulation, multilevel and approximate
  control-variate estimators, MCMC diagnostics and simulation-based
  calibration are not exercised here.
- One sample size per case. A coverage shortfall at small `n` says nothing
  about large `n`, and a pass at one `n` does not transfer to another.
- Rare-event probabilities of 1e-6 and below, and discontinuous integrands in
  higher dimension, are not tested; only `p = 1e-3` and a 3-dimensional
  indicator are.
- The RQMC interval is the library's Student t over ten replicate means;
  that this interval covers here is no guarantee for other integrands.
- The analytic figures for the Pareto variance, the AR(1) variance of the
  mean and the exact binomial coverage are classical or derived formulas
  recorded as EQ-MLAB-MCSE-003 to EQ-MLAB-MCSE-005; the normal tail
  `erfc(4 / sqrt 2) / 2` has no record and is checked against Simpson
  quadrature in the test. None was taken from a source read for this
  report.

## Reproducing

```text
python benchmarks/stochastic_calibration.py --partition validation
python benchmarks/stochastic_calibration.py --partition development --replicates 200
python -m pytest tests/test_stochastic_calibration.py -q
```

The script exits with status 1 when a calibration case fails its rule or a
negative control is not detected; the recorded run therefore exits with 1,
because C1 and C2 failed.

References: [REF-MORRIS-WHITE-CROWTHER-2019, Table 6] (performance
measures and their Monte Carlo standard errors), [REF-WILSON-1927],
[REF-OWEN-2013], [REF-LECUYER-NAKAYAMA-OWEN-TUFFIN-2023],
[EQ-MLAB-MCSE-001], [EQ-MLAB-MCSE-003], [EQ-MLAB-MCSE-004],
[EQ-MLAB-MCSE-005].
