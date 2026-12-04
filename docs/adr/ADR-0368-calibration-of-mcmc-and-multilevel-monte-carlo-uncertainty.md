# ADR-0368: Calibration of the uncertainty reported by MCMC and multilevel Monte Carlo

- Status: Accepted (a benchmark, its stored results and tests; no library code changed)
- Date: 2026-12-04

## Context

`inference.monte_carlo_standard_error` attaches a standard error to a
posterior mean from the effective sample size of the chains
(EQ-MCMC-MCSE-001), `inference.split_rhat` and `effective_sample_size` report
convergence, `inference.simulation_based_calibration` tests the rank
uniformity of a posterior sampler (EQ-SBC-RANK-001), and
`monte_carlo.multilevel_monte_carlo` reports a sampling standard error and an
extrapolated bias for a telescoping estimate (EQ-MC-MLMC-001, EQ-MC-MLMC-003).
Unit tests check each formula. Nothing measured whether `mean +/- 2 SE` from
these routines covers the truth as often as it claims, whether the standard
error matches the spread of the estimates, whether the diagnostics flag a
sampler that is wrong, or what the reported bias of the multilevel estimator
is worth against a bias that is known exactly.

The stochastic calibration suite (ADR-0351), the sequential stopping benchmark
(ADR-0360) and the trace and log-determinant benchmark (ADR-0363) set the
pattern: a protocol written before the recorded run, disjoint development and
validation seeds, a digest of literals, stored per-replicate columns and a
fast test that recomputes every figure from them. Their protocols, digests
and results are not touched here.

No source was read for this change. Every formula the benchmark uses exists in
the registry already; no equation is added.

## Decision

1. **`benchmarks/mcmc_mlmc_calibration.py`** (standalone; not part of the
   installed package). Its docstring is the protocol. Units (numbered 0 to 22
   for the seed formula `base + 10000 c + i`, bases 4000000 for development
   and 8000000 for validation; `assert_disjoint_partitions` refuses an
   overlap):
   - MCMC, units 0 to 14: the library `adaptive_metropolis`, four chains from
     over-dispersed starts, 1000 warm-up iterations per chain, 200, 1000 and
     5000 kept draws per chain, on `N(2, 1.5^2)`, a correlated bivariate
     normal (correlation 0.9, means 1 and -2, two coordinates) and
     `Gamma(3, 1.5)` (mean 2). Warm-up draws enter neither the estimate, nor
     the MCSE, nor the ESS, nor the R-hat (a test checks that each chain keeps
     `draws` states and that the evaluation count is `1 + warmup + draws`).
   - Negative controls, on the gamma mean: `nc-accept-gamma`, a random-walk
     sampler written in the benchmark (never in `src`) that accepts when
     `log(1 - U) < (log p(x') - log p(x)) / 2`; it leaves `p^(1/2)` invariant,
     `Gamma(2, 3/4)` with mean 8/3, and `nc-rate-gamma`, the library sampler
     on `Gamma(3, 1.65)` (mean 20/11), both compared with the claimed mean 2.
   - MLMC, units 15 to 17: Euler paths of geometric Brownian motion
     (`mu = 1`, `sigma = 0.5`, `S_0 = T = 1`, payoff `S_T`), level `l` with
     `2^l` steps, coarse increments summed from the fine ones, fixed
     allocations `N_l = max(2, base // 2^l)` through `multilevel_monte_carlo`.
     The mean of the level-`l` payoff is exactly `(1 + mu / 2^l)^(2^l)` (the
     steps are independent with mean `1 + mu h`), so the finest-level target
     `E[P_L]`, the continuum limit `e^mu` and the exact bias are known. The
     primary endpoint is the coverage of `E[P_L]`; the coverage of `e^mu` is
     reported separately, with the interval `2 SE` and with `2 rmse_estimate`
     of the library.
   - SBC, units 18 to 22: the conjugate normal model (`theta ~ N(0, 1)`, five
     observations of unit noise), `N = 300` data sets, `L = 99` draws, 20
     bins, 20 runs per configuration. Dependence is handled as Talts et al.
     advise: the library Metropolis chain is thinned by 10 (`sbc-rwm-thin10`),
     the share `ESS / L` of the thinned draws is recorded, and the unthinned
     chain (`sbc-rwm-thin1`) is run as a report-only configuration. Controls:
     exact posterior draws (`sbc-exact`), the wrong acceptance rule
     (`sbc-nc-accept`) and a sampler for a model that assumes noise 1.25
     (`sbc-nc-misspec`). The statistic is the chi-square statistic and
     p-value of `simulation_based_calibration` per run; the pooled test adds
     the 20 rank histograms and applies a chi-square test with 19 degrees of
     freedom, flagged below 0.01.
2. **Rule and power.** The nominal level of `estimate +/- 2 SE` is 0.9545. A
   row's verdict is `below 0.9545` when the Wilson upper limit of the
   coverage is below it. With `M = 400` the exact binomial probability that
   the rule refutes is 0.0285 at a true coverage of 0.9545, 0.754 at 0.9245
   (three points short), 0.981 at 0.9045 (five points) and above 0.9999 at
   0.8545 (ten points); `power_of_rule(400, p)` computes these and a test
   rederives them. With 15 calibration rows, at least one refutation by chance
   has probability about 0.35 even if every interval is exact.
3. **Order of work.** The protocol (the benchmark file with its docstring and
   digest) was committed as `af1d5013` (2026-12-04T10:49:25+03:00) before any
   recorded run. A smoke run at 3 percent of the replicates, then a development
   run at 25 percent (`--partition development --scale 0.25`, 100 replicates
   per MCMC and MLMC unit and 5 SBC runs per configuration, development seeds,
   215 s, stored as the development summary) checked that the harness runs,
   that the controls behave as designed and what the full run costs. Nothing in
   the protocol was changed after either run; `git diff af1d5013` on the
   benchmark file is empty at the time of the validation run. The validation
   run was started once afterwards and finished at 2026-12-04T08:12:45Z, wall
   time 1097 s.
4. **Stored results**: `benchmarks/results/mcmc-mlmc-calibration-validation-summary.json`,
   `...-validation-replicates.json` (per-replicate estimate, MCSE, ESS and
   R-hat for every coordinate; estimate, SE, bias estimate and weak rate of
   every multilevel replicate; the histogram, chi-square statistic, p-value
   and ESS ratio of every SBC run) and `...-development-summary.json`. They
   are registered as `CALIB-MM-01` in the oracle registry (ADR-0364).
5. **Test.** `tests/test_mcmc_mlmc_calibration.py` checks the digest against a
   payload written in the test, the seed formula, the power figures, the
   closed forms (exact `Fraction` level means and precision matrix), the level
   sampler by a by-hand replay of the first random numbers of a stream, the
   wrong-rule chain against the mean 8/3, the warm-up accounting, and, for
   the stored files, every hit count, Wilson limit, verdict, ratio, ESS
   quantile, R-hat share, bias ratio and pooled chi-square statistic and
   p-value (a chi-square survival function rewritten in the test, and SciPy
   when installed). It reruns replicates of two MCMC units, one multilevel
   unit and one SBC run from their seeds. No test asserts an expected
   outcome of a calibration row.

## Consequences

Recorded validation run (Python 3.12.1, Windows; the Wilson interval is 95
percent). MCMC rows (the verdict column shortens `below 0.9545` and
`consistent with >= 0.9545`):

| unit (coordinate) | role | coverage | Wilson 95% | verdict | sd / mean MCSE | ESS median | R-hat 95th, max | share R-hat > 1.01 |
|---|---|---|---|---|---|---|---|---|
| gauss1d-d200 | calibration | 0.935 | [0.906, 0.955] | consistent | 1.03 | 191 | 1.041, 1.074 | 0.69 |
| gauss1d-d1000 | calibration | 0.960 | [0.936, 0.975] | consistent | 1.01 | 914 | 1.008, 1.019 | 0.03 |
| gauss1d-d5000 | calibration | 0.935 | [0.906, 0.955] | consistent | 1.03 | 4503 | 1.001, 1.003 | 0.00 |
| gauss2d-d200 (x0) | calibration | 0.953 | [0.927, 0.969] | consistent | 0.94 | 95 | 1.080, 1.184 | 0.96 |
| gauss2d-d200 (x1) | calibration | 0.960 | [0.936, 0.975] | consistent | 0.92 | 92 | 1.091, 1.209 | 0.94 |
| gauss2d-d1000 (x0) | calibration | 0.945 | [0.918, 0.963] | consistent | 1.00 | 446 | 1.017, 1.032 | 0.30 |
| gauss2d-d1000 (x1) | calibration | 0.948 | [0.921, 0.965] | consistent | 1.00 | 438 | 1.017, 1.029 | 0.33 |
| gauss2d-d5000 (x0) | calibration | 0.965 | [0.942, 0.979] | consistent | 0.98 | 2192 | 1.004, 1.005 | 0.00 |
| gauss2d-d5000 (x1) | calibration | 0.960 | [0.936, 0.975] | consistent | 0.99 | 2157 | 1.003, 1.005 | 0.00 |
| gamma1d-d200 | calibration | 0.927 | [0.898, 0.949] | below | 1.05 | 145 | 1.058, 1.093 | 0.83 |
| gamma1d-d1000 | calibration | 0.968 | [0.945, 0.981] | consistent | 0.96 | 655 | 1.012, 1.023 | 0.10 |
| gamma1d-d5000 | calibration | 0.963 | [0.939, 0.977] | consistent | 0.98 | 3194 | 1.002, 1.004 | 0.00 |
| nc-accept-gamma-d200 | negative control | 0.090 | [0.066, 0.122] | below | 1.06 | 85 | 1.105, 1.224 | 0.95 |
| nc-accept-gamma-d1000 | negative control | 0.000 | [0.000, 0.010] | below | 1.03 | 367 | 1.022, 1.035 | 0.46 |
| nc-accept-gamma-d5000 | negative control | 0.000 | [0.000, 0.010] | below | 1.03 | 1723 | 1.005, 1.008 | 0.00 |
| nc-rate-gamma-d200 | negative control | 0.475 | [0.427, 0.524] | below | 1.00 | 144 | 1.056, 1.089 | 0.84 |
| nc-rate-gamma-d1000 | negative control | 0.015 | [0.007, 0.032] | below | 1.00 | 650 | 1.011, 1.019 | 0.08 |
| nc-rate-gamma-d5000 | negative control | 0.000 | [0.000, 0.010] | below | 1.02 | 3220 | 1.002, 1.004 | 0.00 |

- The library MCSE is calibrated in every row: the ratio of the empirical
  standard deviation of the estimates to the mean reported MCSE lies between
  0.92 and 1.06 for the 12 calibration rows and the 6 negative-control rows.
  The coverage of the 12 calibration rows is 0.927 to 0.968; one row is below
  the nominal level by the rule, `gamma1d-d200` (0.927, upper limit 0.949;
  ESS median 145 for 800 draws), against 0.35 for the chance of one or more
  by luck among 15 calibration rows. The two other 200-draw rows of the
  one-dimensional normal and the bivariate normal are 0.935 to 0.960 and are
  not refuted. No row is refuted at 1000 or 5000 draws.
- Short chains are flagged by R-hat: at 200 draws the share above 1.01 is
  0.69, 0.94 to 0.96 and 0.83 for the three targets, and falls to 0.0 to 0.33
  at 1000 and 0.0 at 5000. A 1.01 rule would therefore reject most correct
  200-draw runs, while their `2 MCSE` interval still covers about as often as
  claimed.
- Both mean-bias negative controls are flagged by the coverage rule at every
  chain length (coverage 0.090 and 0.475 at 200 draws, 0.000 to 0.015 above).
  The MCSE of the controls is as well calibrated as that of the correct
  samplers (ratio 1.00 to 1.06) and their R-hat does not separate them from the
  correct samplers: it reports mixing, not the target. The MCSE measures the
  sampling error about the distribution the chain actually has; a bias from a
  wrong target or a wrong acceptance rule is invisible to it and to R-hat and
  needs an exact value or SBC.

MLMC rows (400 replicates; fixed allocations):

| unit | coverage of E[P_L] | Wilson 95% | sd / mean SE | continuum with 2 SE | continuum with 2 rmse | bias est / exact bias (q10, q50, q90) | mean alpha |
|---|---|---|---|---|---|---|---|
| mlmc-L3-n500 | 0.963 | [0.939, 0.977] | 0.99 | 0.147 | 0.983 | 1.08, 2.21, 5.20 | 0.52 |
| mlmc-L3-n4000 | 0.948 | [0.921, 0.965] | 1.01 | 0.000 | 1.000 | 1.66, 2.15, 2.71 | 0.50 |
| mlmc-L5-n4000 | 0.950 | [0.924, 0.967] | 1.01 | 0.542 | 0.993 | 1.39, 2.01, 2.79 | 0.69 |

- The reported standard error is calibrated for the finest-level target: coverage
  0.948 to 0.963 and ratio 0.99 to 1.01. The coverage of `e^mu` by `2 SE` is
  0.147, 0.000 and 0.542: the interval is about `E[P_L]`, not about the
  continuum limit, and the exact bias is 0.152 and 0.041. The interval
  `2 rmse_estimate` covers `e^mu` in 0.983, 1.000 and 0.993 of the replicates.
- The reported `bias_estimate` is about twice the exact bias in every case (the
  median ratio is 2.21, 2.15 and 2.01; 10th to 90th percentile 1.08 to 5.20 at
  the smallest allocation). The cause is the extrapolation, not the sampling
  noise: the weak rate that the library fits to the level means is 0.50 for
  `L = 3` and 0.69 for `L = 5` (mean over replicates 0.50 to 0.69), well below
  the asymptotic rate 1, because the means of the first levels are not yet
  asymptotic. With the exact level means in place of the estimates, the same
  regression gives rates 0.5036 and 0.6764 and the extrapolation of the
  library (`m_L / (2^alpha - 1)`, largest of three terms) is 2.12 and 1.97
  times the exact bias, close to the stored median ratios of the two larger
  allocations (2.15 and 2.01). The estimate errs on the
  safe side at these levels; it is not an estimate of the bias. (Computed in
  a one-off script from `Fraction` level means; see the notes.) The adaptive
  driver and its stopping on this bias are not exercised.

SBC rows (20 runs of 300 data sets each; 6000 ranks per configuration):

| configuration | role | pooled chi-square (19 df) | pooled p | flagged | runs with p < 0.05 | Wilson 95% | mean ESS / L |
|---|---|---|---|---|---|---|---|
| sbc-exact | calibration | 32.9 | 0.0246 | no | 0.05 | [0.009, 0.236] | 0.985 |
| sbc-rwm-thin10 | calibration | 16.3 | 0.634 | no | 0.00 | [0.000, 0.161] | 0.959 |
| sbc-rwm-thin1 | report only | 60.1 | 3.67e-06 | yes | 0.15 | [0.052, 0.360] | 0.267 |
| sbc-nc-accept | negative control | 960.0 | 1.83e-191 | yes | 1.00 | [0.839, 1.000] | 0.944 |
| sbc-nc-misspec | negative control | 194.8 | 3.71e-31 | yes | 0.35 | [0.181, 0.567] | 0.957 |

- The exact-posterior control has a pooled p-value of 0.0246 (not flagged at
  0.01; one run of twenty has p below 0.05). The thinned library chain has
  pooled p 0.634 and none of its runs rejects at 0.05: no departure from
  uniform ranks is detected, which is a statement about 6000 ranks and
  not a proof of calibration. The effective sample size of its thinned draws is
  0.959 of `L`, so thinning by 10 leaves nearly independent draws for this
  chain.
- The same chain without thinning has `ESS / L` of 0.267, a pooled p of
  3.7e-6 (flagged) and 15 percent of the runs below 0.05; the pooled histogram
  has 407 and 350 ranks in the first and last bins against 300 expected. This
  report-only row shows what the SBC caveat says: autocorrelated draws make the
  rank test reject a correct sampler.
- Both negative controls are flagged (pooled p 1.8e-191 and 3.7e-31). The wrong
  acceptance rule has a hump (72 and 67 ranks in the outer bins, 395 to 470 in
  the middle: posterior too wide) and is flagged in all 20 runs; the
  misspecified model is also too wide (169 and 185 against 300 in the outer
  bins) and is flagged in 7 of 20 runs, so a single SBC run of 300 data sets
  detects it only sometimes, and the pooled test does.
- A bias that the mean cannot show is shown by SBC: the wrong acceptance rule
  on the normal target leaves the mean unchanged (`p^(1/2)` of a normal is a
  normal with the same mean and twice the variance); the MCMC rows use the
  skewed gamma for this reason, and `sbc-nc-accept` shows the variance error on
  the normal model.

Limits. Four chains and a fixed warm-up of 1000 iterations; one adaptive
sampler; targets with finite variance and quick mixing; no multimodal target,
no Hamiltonian sampler, no quantile MCSE (`mcse_quantile`) or bulk and tail
ESS coverage; the ratio of the standard deviation to the MCSE is one number per
row without an interval; the SBC pooled test adds histograms of runs and is not
a test with a stated multiplicity correction across configurations; the MLMC
problem has a smooth Lipschitz payoff and Euler paths, and no adaptive,
barrier or digital payoff. Wall time of 1097 s is in the 20-minute budget; the
sum of the per-row times (1382 s) counts each coordinate of the bivariate
target twice.

## Verification evidence

Commands run in the worktree on Python 3.12.1 (Windows) unless stated.

- Smoke run: `python benchmarks/mcmc_mlmc_calibration.py --partition
  development --scale 0.03 --out-dir <scratch>`: 31 s.
- Development run: `python benchmarks/mcmc_mlmc_calibration.py --partition
  development --scale 0.25 --out-dir <scratch>`: 215 s, stored.
- Validation run (once): `python benchmarks/mcmc_mlmc_calibration.py
  --partition validation`: 1097 s; the digest in both stored files is
  `0b14cff8d08f10ea524e4a340b2c6ce3dbf2a47cf1c6f8469f328119f221c3ba`.
- `python -m pytest tests/test_mcmc_mlmc_calibration.py
  tests/test_documentation_contract.py tests/test_architecture.py
  tests/test_stability.py tests/test_oracle_registry.py -q -p no:cacheprovider`:
  58 passed, 13 subtests passed. `python -m pytest tests/test_release_evidence.py
  -k benchmark`: 2 passed (every JSON file of `benchmarks/results` has its
  digest). The test file alone: 15 tests, 2.4 s.
- Python 3.11.15, `-m unittest test_mcmc_mlmc_calibration test_oracle_registry`:
  44 tests OK (1 skipped: the optional SciPy comparison of the chi-square
  survival function; the stored-result checks and the reruns from seeds ran).
- `python tools/generate_oracle_registry.py --write`, then without a flag: exit
  0; `python -m unittest test_oracle_registry`: 29 tests OK. The test
  `test_fifteen_acceptance_fixtures_and_the_data_fixtures` enumerates the
  stored-data fixture IDs and gained `CALIB-MM-01` (one line and its docstring).
- `ruff check` and `ruff format --check` on the benchmark, the test and
  `tools/oracle_registry_metadata.py`: clean. `mypy --strict` on the benchmark
  (with `MYPYPATH=src`): no issues. No file under `src/` changed, so no
  signature snapshot or API reference was regenerated.
- The exact-level-mean rates and extrapolations in the consequences come from a
  one-off script with `Fraction` level means (regression of `log2 |E Y_l|` on
  `l` for `l = 1..L`; `L = 3`: rate 0.5036, estimate 0.3232 against the exact
  bias 0.1525; `L = 5`: rate 0.6764, estimate 0.08142 against 0.04129).
