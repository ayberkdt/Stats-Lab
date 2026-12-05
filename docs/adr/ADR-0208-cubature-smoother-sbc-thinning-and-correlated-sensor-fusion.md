# ADR-0208: Cubature smoother, thinning of calibration draws and correlated-sensor fusion

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

Work package 11 of the measurement roadmap lists three open items in fusion
and inference. The unscented smoother of ADR-0202 has no cubature
counterpart. The simulation-based calibration of `stats.inference.bayesian.sbc` states that
posterior draws should be nearly independent and leaves the thinning of
Markov-chain output to the caller. The Student-t fusion of ADR-0202 gives
one weight to a whole block, so it cannot flag one reading inside a
correlated block, and it assumes independent blocks, so errors that are
correlated across sensors have no home.

## Decision

1. **New module `measurement.estimation.cubature_smoother` (layer 5)**, standard
   library only, reusing the helpers of `measurement.estimation.unscented_smoother`
   (imported, not edited): `cubature_unit_points` and `cubature_expectation`
   give the third-order spherical rule with the `2n` points
   `+-sqrt(n) e_i` (Algorithm 3.26 of the course booklet of Särkkä, 2012)
   [EQ-MEAS-FUS-040]; `cubature_kalman_filter` is the additive filter
   (Algorithm 3.27) and `cubature_rts_smoother` the additive smoother
   (Algorithm 4.8), with `CubatureFiltered` and `CubatureSmoothed`
   [EQ-MEAS-FUS-041]. The conventions are those of the unscented smoother:
   states `x_0 .. x_T`, a missing observation is a prediction-only step, an
   indefinite covariance is refused.
2. **New module `measurement.inference.sbc_thinning` (layer 5)** on top of
   `stats.inference.bayesian.sbc` (layer 2): `thinning_rule` finds the thinning step of
   Section 5.1 of Talts et al. (2018) from the smallest effective sample
   size of the indicators at the 19 equispaced empirical quantiles,
   `thin_chain` keeps every step-th state, and `thinned_posterior_sampler`
   wraps a chain sampler as the `posterior_sampler` of
   `simulation_based_calibration` following Algorithm 2 (rerun for `L` times
   the step, thin to `L` states, one step for all coordinates, a first
   thinning by 2 for an antithetic chain) [EQ-MEAS-FUS-042]. The effective
   sample size is the existing `stats.inference.mcmc.core.quantile_effective_sample_size`.
   The paper prints the rule as thinning by `N / N_eff`; rounding that to an
   integer, using the split-chain estimator and refusing a step above
   `max_stride` are choices made here and are documented in the module.
3. **New module `measurement.estimation.fusion_correlated` (layer 5)**:
   `common_mode_covariance` builds the joint covariance of sensors with a
   correlated systematic part (`Sigma_jk = delta_jk R_j + rho_jk tau_j tau_k
   1 1'`) [EQ-MEAS-FUS-043], `assemble_block_covariance` places any
   cross-covariance blocks, and `correlated_gls_fusion` is generalized least
   squares over the stacked blocks with the covariance
   `(A' Sigma^-1 A)^-1`, the weights and the chi-square statistic
   [EQ-MEAS-FUS-044]. `cholesky_t_fusion` and `cholesky_t_log_likelihood`
   give each whitened reading of a correlated block (whitening by the lower
   Cholesky factor of its covariance) an independent Student-t scale-mixture
   weight, fitted by expectation-maximization with an optional estimated
   scale and degrees of freedom (the root finder of
   `measurement.estimation.fusion_student_t` is reused) [EQ-MEAS-FUS-045].
4. **Honest limits.** The cubature rule is exact to degree three only. The
   thinning step is an estimate from a short chain and leaves some
   autocorrelation. The per-reading weights belong to decorrelated
   residuals: they are per reading only for a diagonal covariance, one bad
   reading also lowers the weights of the later whitened components, and a
   different order of the readings is a different model. The covariance of
   the Student-t location is asymptotic and ignores the estimation of `nu`
   and `s`.

## Consequences

- The cubature smoother duplicates no sigma-point code: its moments and
  helpers come from the unscented module, and it is bitwise equal to the
  unscented smoother with `alpha = 1`, `beta = 0`, `kappa = 0` on the test
  pendulum.
- `stats.inference.bayesian.sbc` is not edited; the thinning lives in layer 5 because the
  wrapper is a measurement workflow, and the dependency points downwards.
- Not started: non-additive (augmented) cubature and unscented smoothers,
  higher-order cubature rules, errors correlated across sensors by a model
  other than the common-mode one (any joint covariance is accepted, only that
  builder is provided), per-reading weights that do not depend on the order
  of readings, the truncation rules of Geyer for thinning, and the
  estimation of the cross-sensor correlation itself.

## Verification evidence

`tests/test_measurement_fusion_cubature.py` (no stored fixture exists for
these additions; every number is a closed form or an independent route, the
test names start with `wp11g`; 32 tests):

- Unit points `+-sqrt(n) e_i` with unit second moment; ten moments of degree
  at most three of a correlated two-dimensional normal exact at 1e-12;
  `E[x^4] = 3` for `N(0, 1)` is not reproduced (the rule gives 1).
- Scalar random walk, one observation 2: filtered 4/3 and 2/3, gain 1/2,
  smoothed 2/3 and 2/3, log-likelihood from the closed form, at 1e-12.
- Linear 2-state model, 25 steps: equal to
  `measurement.estimation.multirate_fusion.rts_smoother` within 1.2e-15 (means), 5.0e-16
  (covariances) and 2.4e-15 (gains), tested at 1e-10.
- Pendulum with a sine observation, 30 steps: equal to
  `unscented_rts_smoother(alpha=1, beta=0, kappa=0)` within 0.0 (means,
  covariances, log-likelihood 21.5868), tested at 1e-10.
- 60 seeded runs of 40 steps (4800 components): pooled RMSE filter 0.14770,
  smoother 0.05614; 95 per cent coverage 0.9383 (filter), 0.9594
  (smoother); a missing step is prediction only; smoothed variances do not
  exceed filtered ones.
- Thinning rule: a 20000-draw AR(1) chain with coefficient 0.9 has
  `N_eff = 1451.5`, step 14 (the mean has 19); coefficient 0.3, step 2;
  antithetic pairs `(u, -u)` are flagged and thinned by 2; a negatively
  correlated AR(1) chain is not flagged because the smallest quantile size
  stays below `N`.
- SBC with a stationary AR(1) sampler (coefficient 0.9) of the posterior
  `N(y / 2, 1 / 2)` (seed 1, 400 replicates, 64 draws, 20 bins): rank-test
  p-value 1.3e-12 without thinning and 0.2513 with thinning, mean step 17.64
  (range 2 to 52); a sampler with its mean shifted by 0.5 is still rejected
  after thinning (p = 2.6e-49); an independent sampler through the wrapper
  gives p = 0.5032 (seed 2); a near-unit-root chain is refused at
  `max_stride = 5`. Exploratory runs with seeds 2 to 6 (not part of the test)
  gave unthinned p between 3e-14 and 1.4e-3 and thinned p between 0.058
  and 0.80, so the thinned histogram is not rejected at 0.05 in any of the six
  seeds but is close to it in two.
- Common-mode covariance: every entry of a 6 x 6 matrix from three blocks
  (2, 1 and 3 readings) equals the formula; assembling the cross blocks gives
  it back at 1e-12; an indefinite correlation matrix, a negative scale and a
  non-positive-definite assembly are refused.
- Correlated GLS: two sensors, equal variances 0.05, correlation 0.7:
  variance 0.0425 (computed 0.0425000000005) and weights 0.5; the closed
  form for unequal variances at 1e-9; three blocks with a line design:
  estimate (1.06523, 0.665869), `chi^2 = 0.933666`, equal to `gls_fusion` to
  3.3e-16 and 2.1e-17; Nelder-Mead on an independently coded explicit-inverse
  chi-square within 1e-6; 3000 simulated data sets: variances 0.036284
  (MCSE 0.000937) and 0.013368 (0.000345) against 0.035710 and 0.013811;
  a covariance without the cross terms differs by more than 5 per cent.
- Per-reading t weights: diagonal covariances equal `student_t_fusion` on
  one-reading blocks at `nu = 4` (10.019792861, difference 1.8e-15);
  `nu = 1e9` equals `gls_fusion` on the block-diagonal covariance (2.1196041,
  difference 3.0e-10); eight correlated blocks with one reading shifted by 4,
  `nu = 3`: EM 2.04818131 against Nelder-Mead 2.04818130, log-likelihood
  -11.628431, score below 1e-6; scale estimated: (0.98977, 0.29724) against
  a two-parameter search; 90 readings from `t_3`: `nu = 2.7960`,
  `s = 0.41555`, no grid point of `(x, nu, s)` more likely; an outlier of 6
  in a block of three gets weight 0.0044 (neighbouring whitened component
  0.0378) and moves the estimate by 0.00085 against 0.10936 for the Gaussian
  fit; reversing the order of the readings moves the estimate from 2.035737
  to 2.054853; 1500 simulated fits at known `nu = 5`, `s = 0.3`: variance
  0.002902 (MCSE 0.000106) against the formula 0.002677 (2.1 standard
  errors).

References: [REF-SARKKA-2012-BOOKLET], [REF-TALTS-ETAL-2018],
[REF-LANGE-LITTLE-TAYLOR-1989], [REF-DEMPSTER-LAIRD-RUBIN-1977].
