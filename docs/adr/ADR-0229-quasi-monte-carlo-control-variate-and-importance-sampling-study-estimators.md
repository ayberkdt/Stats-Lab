# ADR-0229: Quasi-Monte Carlo, control-variate and importance-sampling study estimators (R-C)

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Research direction R-C of the measurement roadmap studies how estimators of an
expected-information-gain integral behave. ADR-0190 measured the nested and
Laplace estimators against the closed form. The library already has the
building blocks of three further estimators: `uq.sampling.rqmc_mean` (randomized
quasi-Monte Carlo on the unit cube with a standard error from independent
replicates), `uq.monte_carlo.estimate_control_variate` (one control, scalar) and
`uq.monte_carlo.estimate_importance_sampling` (ordinary form, scalar target).
What is missing for a study is an estimator over a standard normal vector of
any dimension, a control-variate estimator with several controls and a
closed-form residual variance, a self-normalised importance estimator with its
effective sample size and standard error, and an integrand whose exact
expectation is the gain of a design, so that every estimator has an exact
answer. The roadmap's novelty protocol forbids claiming novelty without an
extensive literature search, and none was done.

No source was read for this change. The general texts in the references file
(`REF-OWEN-2013`, `REF-GLASSERMAN-2003`, `REF-L-ECUYER-2018`,
`REF-ROBERT-CASELLA-2004`) are named as general references only; every formula
is derived here and checked by an independent route in the tests.

## Decision

1. **A new module `measurement.design.metrology.variance_reduction` (layer 5)**, standard
   library only, reusing `uq.sampling.rqmc_mean` for the randomized point sets:
   - `randomized_qmc_normal_mean` (Halton points with random digit
     permutations, or a randomly shifted lattice) maps the cube points through
     the standard normal inverse distribution function; the error estimate is
     `s / sqrt(R)` from the `R` independent replicate means, and `plain_normal_mean`
     is the plain counterpart [EQ-MEAS-DES-036];
   - `control_variate_normal_mean` (several controls of known mean, the
     coefficient `S_hh^-1 s_hg` fitted on the same draws) and
     `optimal_control_variate` (the closed form `sigma^2 - c' H^-1 c`)
     [EQ-MEAS-DES-037];
   - `importance_sampling_normal_mean` (diagonal normal proposal, plain and
     self-normalised estimates, standard errors and the effective sample size
     `(sum w)^2 / sum w^2`) [EQ-MEAS-DES-038];
   - `gain_integrand`: the outer-loop integrand
     `g = (1/2) y' K^-1 y - (1/2) e' C^-1 e + (1/2) ln(det K / det C)` of a
     linear-Gaussian design with a shared offset, whose mean is the exact
     physics-only gain, with two centred quadratic forms as controls
     [EQ-MEAS-DES-039];
   - `reduction_error_study`: bias, MCSE, root-mean-square error and mean
     reported standard error of named estimators over seeds, with the ratio of
     two errors [EQ-MEAS-DES-040].
2. **Derived here.** Unbiasedness of a randomized replicate (every point is
   uniform on the cube), the variance `sigma^2 - c' H^-1 c` of the optimal
   control variate, the importance weights, `E_q w = 1` and
   `E_q w^2 = exp(|m|^2)` for unit scale, and the gain integrand are textbook
   or elementary results derived in this change and each checked by an
   independent route (hand moments of a scalar design, brute-force grid,
   `NormalDist.pdf`, another implementation of the effective sample size, the
   library's closed-form gain, seeded simulation within the standard error).
3. **Estimated coefficients are not hidden.** The fitted control coefficient
   makes the estimate biased by order `1 / N` and the reported standard error
   slightly small; the closed form is the limit, and the tests compare the
   simulated mean squared error with it within the Monte Carlo standard error.
4. **No novelty claim and no rate claim.** The error ratios of the quasi-Monte
   Carlo estimators to plain Monte Carlo are measurements for one integrand,
   dimension, budget and seed.

## Consequences

- Not started: quasi-Monte Carlo, control-variate and importance sampling for
  the nested (inner) loop, multilevel and multifidelity variants, a control
  variate from a Laplace approximation, an adaptive proposal, a nonlinear
  forward model (where the inner expectation is not exact) and the contrastive
  bound; posterior modes and model errors as study axes; held-out evaluation;
  the other R-A, R-B, R-C, R-E items listed in the ledger row.
- The gain integrand is for a zero prior mean and independent noise with a
  shared offset; it is the exact-inner outer loop only.
- The importance sampler uses a diagonal normal proposal; weights with an
  infinite second moment make the standard error unreliable, and the effective
  sample size is the warning.
- The ratios and mean squared errors below hold at the stated budgets and
  seeds. They are not rates.

## Verification evidence

`tests/test_measurement_research_reduction.py` (26 tests). The roadmap has no
fixture for these estimators, so the oracles are named `ORACLE-...` in the test
docstrings and are analytic or independent recomputations:

- ORACLE-GAIN-EXACT: the gain integrand's closed form equals
  `exact_design_information_gain(...).physics_only` for a four-run design with
  basis `(1, x)`: 2.253726 nats with no offset (difference 4.4e-16) and
  1.770048 nats with offset variance 0.3 (2.2e-16). ORACLE-GAIN-SCALAR:
  `0.5 ln(1 + 4 / 0.5)` = 1.098612 at 1e-12. ORACLE-GAIN-POINT: `g` at one
  point equals the hand formula at 1e-12. ORACLE-GAIN-MC and
  ORACLE-GAIN-VARIANCE: plain Monte Carlo of `g` covers the exact gain within 4
  standard errors, and the sample variance of `g` equals `s / (s + r)` = 0.8889
  within 4 standard errors (fourth-moment error).
- ORACLE-EXP-SUM and ORACLE-QMC-CALIBRATION: `E exp(0.3 sum z)`,
  `d = 3`, is `exp(0.135)`; both rules are within 4 standard errors, and over 40
  seeds the mean estimate is within 4 MCSE and the mean reported variance
  matches the observed variance of the estimates.
- ORACLE-QMC-RATIO (budget 512 evaluations, 100 repetitions, seed 5): root-mean-
  square error 0.030158 for plain Monte Carlo, 0.009155 for 8 Halton replicates
  of 64 points and 0.008693 for 8 lattice replicates of 61 points; ratios to
  plain Monte Carlo 0.3036 and 0.2882. Measured at this integrand and budget
  only; no rate is asserted.
- ORACLE-CV-EXP: `e^2 - 2e` from `sigma^2 = e^2 - e`, `c = sqrt(e)` at 1e-12.
  ORACLE-CV-BRUTE: no coefficient on a grid of 601 beats the closed form.
  ORACLE-CV-GAIN: residual `s r / (s + r)^2` at 1e-12 from hand moments.
  ORACLE-CV-SIM: mean squared error of the estimator 0.005693 against
  `(e^2 - 2e) / N` = 0.004881 (`N = 400`, 300 seeds), plain 0.012986 against
  0.011677, both within 4 MCSE; the measured excess of the estimated-coefficient
  estimator over the closed form is about 17 percent of the closed value at
  this `N`, which is within 4 MCSE of zero excess. ORACLE-CV-GAIN-SIM: 2.333e-4
  against 2.469e-4 (`s = 4`, `r = 0.5`, 200 seeds) and variance ratio 0.1092
  against `r / (s + r)` = 0.1111. ORACLE-CV-EXACT: `f = 2 h + 3` reproduced.
- ORACLE-IS-NOMINAL: the nominal proposal gives weights exactly one and
  estimates equal to plain Monte Carlo at 1e-12, ESS = 500. ORACLE-IS-WEIGHT:
  weights equal `NormalDist.pdf` ratios at 1e-12 (shift (0.3, -0.2), scale
  (1.2, 0.8)). ORACLE-IS-UNBIASED (200 seeds, `N = 500`, shift 0.5): mean plain
  estimate 1.010921 (MCSE 0.007434) against 1, mean weight within 4 MCSE of 1.
  ORACLE-IS-ESS: equal to `(sum w)^2 / sum w^2` and to the filtering module's
  value at 1e-12; the mean of `sum w^2 / N` is 1.638725 (MCSE 0.011966) against
  `exp(0.5)` = 1.648721. ORACLE-IS-SELFNORM: the mean reported variance of the
  self-normalised estimate matches the observed squared error within 4 MCSE.
- ORACLE-STUDY-ROWS: bias, MCSE, RMSE, mean standard error and ratio equal a
  hand computation from known errors at 1e-12; every repetition of every
  estimator gets its own named stream.
