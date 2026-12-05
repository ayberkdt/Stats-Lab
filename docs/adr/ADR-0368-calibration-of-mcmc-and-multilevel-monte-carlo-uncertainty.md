# ADR-0368: Calibration of the uncertainty reported by MCMC and multilevel Monte Carlo

- Status: Accepted (a benchmark, its stored results and tests; no library code changed)
- Date: 2026-12-04

## Context

`stats.inference.monte_carlo_standard_error` attaches a standard error to a
posterior mean from the effective sample size of the chains
(EQ-MCMC-MCSE-001), `stats.inference.split_rhat` and `effective_sample_size` report
convergence, `stats.inference.simulation_based_calibration` tests the rank
uniformity of a posterior sampler (EQ-SBC-RANK-001), and
`uq.monte_carlo.multilevel_monte_carlo` reports a sampling standard error and an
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
     bins, 20 runs per configuration. Dependence is handled as the
     docstring of `stats/inference/bayesian/sbc.py` states (thin the chain; the advice is
     from Talts et al., which was not read here): the library Metropolis chain is thinned by 10 (`sbc-rwm-thin10`),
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
   rederives each of the four from the mass function (0.754 as a value
   between 0.75 and 0.76, the last as above 0.9999). With 15 calibration
   rows the expected number of refutations by chance is 15 x 0.0285 = 0.43,
   and the probability of at least one is at most about 0.35 if the rows were
   independent (0.29 with each bivariate run counted once, because its two
   coordinates come from the same chains).

   *Erratum to the protocol docstring* (the file is frozen as committed in
   `af1d5013` and is not edited): it says "With 30 or so calibration rows, one
   or two spurious refutations are therefore expected by chance". There are 15
   calibration rows (12 MCMC and 3 MLMC); the correct figures are 0.43
   expected and 0.35 for at least one, as above.

   *Known limit of the frozen helper*: `power_of_rule` raises `ValueError`
   (math domain error) at a true coverage of exactly 0 or 1, where the answers
   would be 1 and 0. It is never called with those values (the benchmark does
   not call it at all; the test calls it at 0.8545 to 0.9545).
3. **Order of work.** The protocol (the benchmark file with its docstring and
   digest) was committed as `af1d5013` (2026-12-04T10:49:25+03:00, 07:49:25Z)
   before any recorded run. The order was: a smoke run at 3 percent of the
   replicates (development seeds, 31 s, not recorded), made at about the time
   of the commit and not necessarily after it (the stored development run
   started 11 s after the commit, so the smoke run preceded the commit or
   overlapped it); then a development run at 25 percent
   (`--partition development --scale 0.25`, 100 replicates per MCMC and MLMC
   unit and 5 SBC runs per configuration, development seeds, 215 s, stored as
   the development summary, started 07:49:36Z). The runs checked that the
   harness runs, that the controls behave as designed and what the full run
   costs. Nothing in the protocol was changed after the development run;
   whether it changed after the smoke run cannot be shown from the timestamps
   (typing-only edits preceded the commit). `git diff af1d5013` on the
   benchmark file is empty at the time of the validation run, which started at
   07:54:28Z, after the development run had finished (07:53:11Z). The validation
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
   the stored files, the hit counts, coverages, Wilson limits (lower and
   upper, including those of the continuum coverages and of the share of SBC
   runs), verdicts, mean errors, spreads and their ratios to the mean reported
   SE, ESS quantiles, R-hat quantiles, maximum and shares, bias-ratio
   quantiles (10th, 50th, 90th), mean weak rate, mean `ESS / L`, the
   cross-check `rmse_estimate = sqrt(se^2 + bias^2)` (a missing bias read as
   zero) and the pooled chi-square statistic and p-value (a chi-square survival function rewritten in the test, and SciPy
   when installed). It reruns from their seeds replicates of four MCMC units (including one
   library-sampler gamma unit, the wrong-rule sampler and the first replicate
   of the bivariate target with both coordinates), three multilevel replicates
   compared on the estimate, SE, bias estimate, weak rate and `rmse_estimate`,
   and one SBC run each of `sbc-exact`, `sbc-rwm-thin10` and `sbc-nc-accept`
   (histogram, statistic and p-value). No test asserts an expected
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

- The ratio of the empirical standard deviation of the estimates to the mean
  reported MCSE (one number per row, no interval; the standard error of such a
  ratio from 400 estimates is about 0.035) lies between 0.92 and 1.05 for the
  12 calibration rows and between 1.00 and 1.06 for the 6 negative-control
  rows. The lowest, 0.92 (`gauss2d-d200`, second coordinate), is about two
  standard errors below 1, so the MCSE is close to calibrated, with a mild
  overstatement of the spread in the shortest bivariate chains.
  The coverage of the 12 calibration rows is 0.927 to 0.968; one row is below
  the nominal level by the rule, `gamma1d-d200` (0.927, upper limit 0.949;
  ESS median 145 for 800 draws), the probability of one or more refutations by luck among 15 calibration rows
  is at most about 0.35 (0.29 with each bivariate run counted once), so a
  single refutation does not show a defect, and it does not show its absence
  either; coverage at 200 draws stays a row to watch. The two other 200-draw rows of the
  one-dimensional normal and the bivariate normal are 0.935 to 0.960 and are
  not refuted. No row is refuted at 1000 or 5000 draws.
- Short chains are flagged by R-hat: at 200 draws the share above 1.01 is
  0.69, 0.94 to 0.96 and 0.83 for the three targets, and falls to 0.0 to 0.33
  at 1000 and 0.0 at 5000. A 1.01 rule would therefore reject most correct
  200-draw runs. Their coverage at 200 draws is 0.935, 0.953 to 0.960 and
  0.927 (the last refuted by the rule); the 200-draw chains are the ones where
  the interval is least trustworthy.
- Both mean-bias negative controls are flagged by the coverage rule at every
  chain length (coverage 0.090 and 0.475 at 200 draws, 0.000 to 0.015 above).
  The MCSE of the controls is as well calibrated as that of the correct
  samplers (ratio 1.00 to 1.06) and, for `nc-rate-gamma`, their R-hat does not
  separate them from the correct sampler (share above 1.01: 0.84, 0.08, 0.00
  against 0.83, 0.10, 0.00 for `gamma1d`); at 5000 draws neither control has a
  run with R-hat above 1.008 while coverage is 0.000. R-hat does partly separate
  `nc-accept-gamma` at 200 and 1000 draws (share above 1.01: 0.95 and 0.46;
  share above 1.1 at 200 draws: 0.07 against 0.00; maximum 1.224 against
  1.093), because the wrong-rule chain also mixes worse. R-hat reports mixing,
  not the target. The MCSE measures the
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
  In `mlmc-L3-n500` one replicate (number 146 of 400) has an undefined bias
  estimate (fitted weak rate -0.0077, so the library returns `nan`): its
  `rmse_estimate` falls back to the SE as documented, it misses `e^mu`, and it
  counts as one of the 7 misses behind the 0.983; the bias-ratio columns of that
  row use the 399 defined estimates.
- The reported `bias_estimate` is about twice the exact bias in every case (the
  median ratio is 2.21, 2.15 and 2.01; 10th to 90th percentile 1.08 to 5.20 at
  the smallest allocation). The cause is the extrapolation, not the sampling
  noise: the weak rate that the library fits to the level means has mean 0.52 and
  0.50 for the two `L = 3` allocations and 0.69 for `L = 5`, well below
  the asymptotic rate 1, because the means of the first levels are not yet
  asymptotic. With the exact level means in place of the estimates, the same
  regression gives rates 0.5036 and 0.6764 and the extrapolation of the
  library (`max_j m_{L-j} 2^(-j alpha) / (2^alpha - 1)`, attained at `j = 1`
  for `L = 3` and `j = 2` for `L = 5`) is 2.12 and 1.97
  times the exact bias, close to the stored median ratios of the two larger
  allocations (2.15 and 2.01). The estimate errs on the
  safe side at these levels: it is biased upward, by a factor that shrinks
  only slowly with the finest level (about 1.3 at `L = 12` for exact means). (Computed in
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
  tests/test_oracle_registry.py tests/test_documentation_contract.py
  tests/test_architecture.py tests/test_stability.py
  tests/test_release_evidence.py -q -p no:cacheprovider` (after the review
  fixes): 123 passed, 111 subtests passed. The test file alone: 15 tests,
  5.2 s. A script that corrupts stored fields (`rhat_q95`, `rhat_q50`,
  `nonfinite_mcse`, `bias_ratio_q90`, `bias_ratio_q10`, `sd_over_mean_se`,
  `coverage_wilson_lower`, `mean_ess_ratio` and others) in a scratch copy makes
  three of the four stored-result tests fail; the fourth checks the header
  and digest only.
- Python 3.11.15, `-m unittest test_mcmc_mlmc_calibration test_oracle_registry`
  (after the review fixes): 44 tests OK (1 skipped: the optional SciPy comparison of the chi-square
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
  bias 0.1525; `L = 5`: rate 0.6764, estimate 0.08142 against 0.04129; the
  largest term is at `j = 1` and `j = 2`; at `L = 12` the ratio to the exact
  bias is 1.31, rate 0.9024).
