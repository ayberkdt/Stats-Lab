# ADR-0351: Stochastic calibration suite with preregistered coverage checks

- Status: Accepted (laboratory script; no public API)
- Date: 2026-12-04

## Context

A test suite that fixes a seed can pass while the interval an estimator
reports covers the truth less often than it claims. The library already has
the pieces to measure that: `methodlab.check_coverage` and
`methodlab.interval_verdict` for a verdict from an interval,
`methodlab.performance_measures` for bias, empirical SD, model SD and
coverage with their Monte Carlo standard errors, `stats.inference.wilson_score_interval`,
and the estimators themselves (`uq.monte_carlo.estimate_mean`,
`uq.monte_carlo.estimate_probability`, `measurement.design.importance_sampling_normal_mean`,
`uq.sampling.rqmc_mean`). What was missing was a fixed design, written down
before the runs, that applies one acceptance rule to several estimators with
analytic targets, keeps the replicate-level outputs and includes cases that
must fail.

No source for the calibration design was read for this change; the
performance measures follow the existing `methodlab` documentation (which
cites the simulation-study literature), and the three analytic figures
(Pareto variance, the variance of the mean of an AR(1) chain, exact coverage
of a binomial interval) are classical or derived here (EQ-MLAB-MCSE-003 to
EQ-MLAB-MCSE-005). The normal tail `erfc(4 / sqrt 2) / 2` has no record; the
test checks it by Simpson quadrature. The AR(1) formula is derived below.

## Decision

1. **A standalone script**, `benchmarks/stochastic_calibration.py`, with the
   protocol in its module docstring: cases, targets, sample sizes, nominal
   level 0.95, `M = 1000` replicates, the seed partition, the primary
   endpoint and the acceptance rule. No `uncertis` module is added; the
   script reuses the estimators and the `methodlab` measures above and
   duplicates none of them.
2. **Cases.** Mean of `U^8` with a normal interval; Pareto(3) mean at
   `n = 50`; a Bernoulli probability `1e-3` with Wilson and, on the same
   replicates, Wald intervals; ordinary importance sampling of `P(Z > 4)`;
   Owen-scrambled Sobol RQMC of a smooth and of an indicator integrand with
   replicate-based standard error; and an AR(1) chain (rho 0.9) treated as
   IID. The AR(1) case and the Wald case are negative controls.
3. **Seed partition.** Replicate `i` of case number `c` uses the integer seed
   `base + 10000 c + i`; development base 1000000, validation base 5000000.
   `assert_disjoint_partitions` raises `ValueError` when two blocks of
   different case numbers or of different partitions overlap, and when two
   cases share a case number without being a pair declared in
   `PAIRED_CASES` (the Wilson and Wald cases, which share a block on purpose);
   it is called before every run.
4. **Acceptance rule.** A case passes when the Wilson 95 percent interval of
   its empirical coverage contains 0.95 (verdict `not refuted` of
   `interval_verdict`) and `|bias| <= 4 MCSE`. A negative control is
   detected when it fails. The rule is applied per case without
   multiplicity adjustment; the expected number of chance failures among the
   calibration cases is stated in the protocol.
5. **Records.** Per-replicate seed, estimate, standard error, limits and
   failure flag are written to JSON (0.76 MB for the validation run, so it
   is committed) with a summary file, a protocol digest and the platform.
   The report is `docs/research/stochastic-calibration.md`, including the
   two calibration cases that failed.
6. **Fast regression test**, `tests/test_stochastic_calibration.py`, runs
   every case on a few replicates of the development seeds and asserts only
   robust facts: disjoint partitions and refusal of overlapping ones, the
   far-below-nominal coverage of the negative control, the exact and
   empirical ordering Wilson above Wald, retained replicate outputs, the
   acceptance rule on synthetic records, and the analytic figures against
   independent computations (a double sum, exact fractions, quadrature).

7. **Derivation of EQ-MLAB-MCSE-004** (derived here). For a stationary chain
   with unit variance and autocovariance `rho^|k|`,
   `Var[X_bar] = n^-2 sum_(i,j) rho^|i-j|`. The diagonal contributes `n`, and
   each lag `k = 1..n-1` occurs for `2 (n - k)` ordered pairs, so
   `Var[X_bar] = n^-2 (n + 2 sum_k (n - k) rho^k) = (1/n)(1 + 2 sum_k (1 - k/n) rho^k)`.
   With `sum_(k>=1) rho^k = rho/(1-rho)` and the tail corrections this tends
   to `(1/n)(1 + rho)/(1 - rho)`, which is 19/n at `rho = 0.9`; at `n = 200`
   the exact factor `n Var[X_bar]` is 18.1. The test compares the closed sum
   with the double sum.
8. **Harness corrections after the validation run** (no seed, size,
   estimator, nominal level, `M` or rule changed): the generators read their
   sample sizes from the case table, so the digest binds the sizes that run;
   the digest also covers the declared pair and four generator constants
   (RQMC randomizations, rare-event probability, AR(1) coefficient, Pareto
   shape), but not the normal quantile, the confidence level, the
   importance-sampling proposal and threshold, the RQMC method name or the
   estimator code, which the git commit pins; the seed check refuses an undeclared duplicated case number;
   fewer than two successful replicates give a reported failure, with the
   misses counted, instead of an exception before any file is written; the
   summary gained misses below and above, the coverage of the lowest quartile
   of the reported standard error and the count behind the standardized-error
   SD, and `mean_reported_se` is now `rms_reported_se` (it is the root mean
   square). The validation partition was rerun and its per-replicate content
   is identical to the first record.

## Consequences

- The recorded run reports two failures of the preregistered rule (C1 and C2,
  both normal-theory intervals for skewed or heavy-tailed integrands at small
  `n`), and the script exits with status 1 for it. This is intended: the
  failure is a result, not a defect of the script. Whether to document the
  limits of `estimate_mean` intervals for such integrands in the guide is
  left to the maintainers.
- The coverage of an RQMC interval, an importance-sampling interval and the
  Wilson interval at `p = 1e-3` is consistent with 0.95 in the recorded run,
  within a band of about 0.014; the run does not show that any of them is
  better than 0.93.
- Not covered: sequential stopping, self-normalized and adaptive importance
  sampling, subset simulation, multilevel and control-variate estimators,
  MCMC diagnostics and simulation-based calibration, probabilities of 1e-6
  and below, and more than one sample size per case.
- Protocol numbers were not changed after a validation result was seen. One
  case number was corrected: a test found after the first validation run that
  the Wald case had its own seed block instead of sharing the Wilson case's
  replicates; the other cases reproduced exactly. The case number is hashed,
  so the digest changed, and the digest before the correction was not
  recorded in a committed file (the uncommitted first-run summary shows
  `65019e73...3d923`). Digests: first committed record `388aa8a3f49a69ff2edd4ecc51f09b0ef25120020bc76fba4d30a3dbad527015`;
  after the harness corrections of Decision 8
  `2872c5c5400bca3a5f3c69105fa5dcb294f023c3b7534059aa427b20b3dd2ee9`. The
  committed development summary was regenerated after the validation run.
- C1's FAIL is fragile: the reviewer's independent 40000-replicate simulation
  gives a true coverage near 0.9355, at which the rule fails at `M = 1000`
  with probability 0.544 (computed for this record). C2 (true coverage near
  0.8804) passes with probability 1.5e-9 (computed for this record). See the report.

## Verification evidence

Commands run in the worktree on Python 3.12.1 (Windows) unless stated.

- `python benchmarks/stochastic_calibration.py --partition validation
  --replicates 1000`: 40 s in total (per case 0.4 s to 13.5 s); validation
  coverages C1 0.927, C2 0.878, C3 Wilson 0.947, C3 Wald 0.864, C4 0.941,
  C5 smooth 0.957, C5 indicator 0.946, C6 0.333; outcomes FAIL, FAIL, pass,
  detected, pass, pass, pass, detected; exit status 1.
- Cross-checks against analytic figures: exact coverage of the Wilson
  interval at `p = 1e-3`, `n = 2000` is 0.94744 (empirical 0.947), of the
  Wald interval 0.86371 (empirical 0.864); the exact SD of the AR(1) mean is
  0.30083 (empirical 0.304). The Pareto(3) analytic SD 0.12247 and the
  empirical 0.115 are a figure only: the fourth moment is infinite, so the
  empirical SD has no valid Monte Carlo standard error.
- `python -m pytest tests/test_stochastic_calibration.py -q -p no:cacheprovider`:
  20 passed (about 10 s); Python 3.11.15 `unittest`: 20 OK.
- Lint and types: `python -m ruff check` and `ruff format` on the script and
  the test; `MYPYPATH=src python -m mypy --strict
  benchmarks/stochastic_calibration.py`: no issues.
