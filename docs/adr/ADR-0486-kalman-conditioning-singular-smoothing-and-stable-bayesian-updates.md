# ADR-0486: Kalman updates that report lost digits, a smoother for singular predictions, and stable inverse and Bayesian formulas

- Status: Accepted
- Date: 2026-12-07

## Context

The filtering, linear inverse and conjugate Bayesian routines were probed
with a very diffuse prior, a very precise sensor, an ill-conditioned
operator and data far from the origin. Each defect below was reproduced on
the previous code before any change and has a test that fails on it.
Severity follows the scale of ADR-0481: P0 is a wrong result reported as
valid with a safety or decision impact, P1 a wrong result reported as
valid, P2 a loss of accuracy or a failure that is reported, P3 a minor
matter.

1. **`kalman_filter` with a very large prior covariance (P1).** The model
   is `F = [[1, 1], [0, 1]]`, `Q = [[0.1, 0.05], [0.05, 0.2]]`,
   `H = [[1, 0]]`, `R = 0.5` with observations
   `[1, 2.1, None, 3.9, 5.2, 5.8]`, compared with the exact joint-Gaussian
   solution in 80-digit arithmetic. With `P_0 = 1e30 I` the log-likelihood
   was `-75.1338795182768` for an exact `-75.36338869540738`, the filtered
   mean was off by `2.6e-3` and the covariance by `1.3e-2` (relative), and
   nothing reported it. With `P_0 = 1e12 I` the log-likelihood was off by
   `3.5e-6` and the smoothed covariance by `8.2e-4`.
2. **`kalman_filter` with a very small noise variance (P2).** With
   `R = 1e-30` and `P_0 = I` the filtered covariance of the small
   component was `1.4e-2` off and the smoothed covariance `6.3e-2` off
   (relative). The noise variance is below the rounding of
   `H P H'` in `S = H P H' + R`, so `S` cannot hold it.
3. **`rts_smoother` refused a valid problem (P2).** With `P_0 = diag(1, 0)`,
   `F = I`, `Q = 0` and `y = [1, 2, 1.5]` the predicted covariance is
   singular, and the smoother raised "predicted covariance at step 3 is not
   positive definite". The same refusal happened at step 2 after the
   `P_0 = 1e30 I` filter above.
4. **`bootstrap_particle_filter` with a precise sensor (P2).** With `N =
   200` particles, `seed = 1` and `R = 1e-8` in the model above, the
   log-likelihood was `-5434237.015545263` for an exact
   `-5.250905396764123`, and the effective sample size was `1.0` at five of
   the six steps. Nothing said so unless the caller read
   `effective_sample_sizes`.
5. **`truncated_svd` beyond the numerical rank (P2).** The only guard was
   "rank must not include a zero singular value". For an `8 x 8` matrix of
   condition `1e20` (numerical rank 6) the solutions for `k = 7` and
   `k = 8` were returned, with relative errors of `3.08` and `1.04`
   against 100-digit arithmetic. `tikhonov` in the same module refuses the
   corresponding case.
6. **`normal_inverse_gamma_update` far from the origin (P2).** The sum of
   squares was taken about a rounded mean. For the readings
   `1e12 + {0.1, 0.2, -0.1, 0.05, 0.3}` and prior mean `1e12` the posterior
   scale was `2.13e-6` off (prior weight 1), `1.25e-5` (weight `1e12`) and
   `1.42e-9` (weight `1e-300`); at an offset of `1e15` the errors were
   `1.97e-2`, `1.16e-13` and `2.37e-2` (relative, against exact rational
   arithmetic).
7. **The beta-binomial log mass cancelled (P2).** The private
   `_log_beta_binomial` of the lot-inspection model was a sum of nine
   log-gamma values. Its absolute error against 80-digit arithmetic was
   `1.79e-3` at `(m, n, a, b) = (1e11, 1e12, 1, 1)`, `1.82e-3` at `(0, 1e12,
   1e-300, 1e-300)`, `9.58e-4` at `(1e12, 1e12, 0.5, 0.5)`, `1.61e-3` at
   `(10, 16, 8e11, 7e10)` and `1.85` at `(1, 2, 1e15, 1e-5)`. The public
   `beta_binomial_pmf` used another form; on 600 seeded cases (counts to
   `1e15`, shapes `1e-300` to `1e6`) it missed a bound of `max(1e-10, 1e-12
   |log mass|)` in 204 cases (590 evaluated, 10 raised), by up to `1.9e10`
   times the bound. It also accepted `x = 2.5` and `x = True` and returned a
   value.
8. **`linear_gaussian_posterior(method="parameter_space")` (P2,
   documentation).** The method forms `I + K'K`, which squares the
   condition number. On an `8 x 8` problem of condition `1e12` its mean is
   `1.8e-9` and its covariance `1.4e-10` off (relative), where the
   data-space method keeps `2.1e-12` in the mean and `2.2e-14` in the
   covariance. The docstring said nothing.

## Decision

1. **The Kalman update reports its conditioning.** For each observed step
   the filter forms the ratio `R_ii / S_ii` of each noise variance to the
   innovation variance, with `S = H P^- H' + R`. The smallest ratio over all
   steps is returned in `KalmanFilterResult.min_noise_ratio` (`None` for no
   observation, and for the extended and unscented filters, which do not
   track it). Steps with a ratio of `1e-6` or more take the Joseph form
   unchanged.
2. **Information form below `2^-53`.** When the ratio is below `2^-53`,
   `S` equals `(H P H')_ii` in doubles and the Joseph form loses `R`. The
   step is recomputed as
   `P^+ = ((P^-)^-1 + H' R^-1 H)^-1`, `K = P^+ H' R^-1`,
   `m^+ = m^- + K (y - H m^-)`. Every term is a sum of positive semidefinite
   matrices, so a small `R` costs no digits. The steps are listed in
   `information_form_steps`. If `P^-` or `R` is not numerically positive
   definite the Joseph result is kept and the step is treated as degraded.
3. **A step that has lost digits is named and warned about.** For a step
   with a ratio below `1e-6` the loss of the filtered covariance is
   estimated as `eps nu` with `nu = max_i P^-_ii (P^-1)_ii`, a measure of
   how close the predicted covariance is to singular after its diagonal is
   scaled to one. The prediction `F P F' + Q` stores entries of the size of
   its largest variance with relative error `eps`, so a direction that a
   precise sensor reveals, and whose variance is `1/nu` of the diagonal, is
   known to about `eps nu` only; no update form recovers it. A step whose
   estimate exceeds `1e-8`, or whose ratio is below `2^-53` while the
   information form is unavailable (the loss is then infinite), is listed
   in `degraded_steps`, and one `KalmanConditioningWarning` (a
   `UserWarning`) names the steps, the smallest ratio and the largest
   estimate. The tolerance `1e-8` was set from the model above with
   `P_0 = p I`: the final filtered covariance has a relative error
   of `1.0e-11` at `p = 1e7` (below the tolerance, no warning), `2.0e-10` at
   `p = 1e8` and `1.4e-7` at `p = 1e12` (warned), so the estimate errs on
   the safe side. The estimate is a
   lower bound of the loss of the covariance form and of the information
   form alike.
4. **The smoother solves on the range of a singular prediction.** The
   smoother gain is `G = C (P^-)^+` with `C = P_f F'`. The rows of `C` lie
   in the range of `P^- = F P_f F' + Q`. When the Cholesky solve raises,
   `rts_smoother` takes the eigendecomposition `P^- = V diag(lambda) V'`,
   keeps the eigenvalues above `64 n eps lambda_max`, and forms
   `G = C V_r diag(1/lambda_r) V_r'`. An eigenvalue below
   `-64 n eps lambda_max` is `ValueError("... not positive semidefinite")`,
   and a row of `C` with a relative part above `1.5e-8` outside the range
   is `ValueError`. A positive-definite prediction takes the Cholesky solve
   as before. The solve on the range is not taken at or after a degraded
   step of the forward pass: a prediction that is numerically singular
   there can be singular through the lost digits alone, and `rts_smoother`
   raises `ValueError` naming the steps. When the forward record lists
   degraded steps and the backward pass does run, `rts_smoother` issues one
   `KalmanConditioningWarning` of its own, because the smoothed moments
   inherit the loss and can amplify it.
5. **Particle degeneracy is a result field and a warning.**
   `ParticleFilterResult.degenerate_steps` lists the steps whose effective
   sample size `1 / sum w_i^2`, after weighting and before resampling, is
   below 2. One particle then carries the whole weight and the likelihood
   increment is the density of a single draw. `bootstrap_particle_filter`
   issues one `ParticleDegeneracyWarning` (a `UserWarning`) naming the
   steps. The weights, the resampling and the estimates are unchanged.
6. **`truncated_svd` uses the numerical rank of `tikhonov`.** A rank whose
   singular value `sigma_k` satisfies `sigma_k <= max(m, n) eps sigma_1`
   is a `ValueError` that states the numerical rank. Ranks inside the
   numerical rank are bit-identical to before.
7. **The conjugate update is formed from exact differences.** With
   `c = fsum(x_i) / n` and `d_i = x_i - c` (exact for readings near each
   other), the sum of squares about the exact mean is
   `S = fsum(d_i^2) - fsum(d_i)^2 / n`. The difference `xbar - m_0` is
   `fsum(c, -m_0, mean(d))`, and the posterior mean uses
   `fsum(c, mean(d))`. The posterior scale is
   `beta' = beta + S/2 + kappa n (xbar - m_0)^2 / (2 (kappa + n))`
   as before.
8. **The beta-binomial log mass is formed through divergences.** With
   `N = n + a + b`, `h(x) = log1p(x) - x` and
   `D = m b - (n - m) a` computed exactly from the integer ratios of the
   floats, the terms `z log z` of Stirling's formula for the nine gamma
   factors combine to four terms of one sign,
   `m h(-D/(N m)) + (n - m) h(D/(N (n - m))) + a h(D/(N a)) +
   b h(-D/(N b))`. The remaining logarithms are of moderate size, the
   Stirling errors come from `stirling_error` of the shared saddle-point
   module, and `h` is summed as a series for `|x| < 1/4`. The helper
   `_log_beta_binomial_mass` is defined once, in the value-of-information
   module, and the lot-inspection model imports it. `beta_binomial_pmf`
   evaluates `exp` of it and refuses a count that is a `bool`, not an
   integer or not finite, where it used to return a value.
9. **The parameter-space posterior is documented.** The docstring of
   `linear_gaussian_posterior` now states the loss and the measured
   numbers, and advises `"data_space"` for ill-conditioned operators.
   No code changed.

## Consequences

- New result fields: `KalmanFilterResult.min_noise_ratio`,
  `information_form_steps`, `degraded_steps` (appended, defaults `None`,
  `()`, `()`) and `ParticleFilterResult.degenerate_steps` (appended,
  default `()`). New classes `KalmanConditioningWarning` and
  `ParticleDegeneracyWarning`, exported from `uncertis.inverse.filtering`.
  A caller that turns warnings into errors will now fail on a diffuse prior
  or a collapsed particle cloud.
- Changed values: a Kalman step with `R_ii / S_ii < 2^-53` returns the
  information-form state and gain, which differ from the Joseph result.
  Where the old result was already accurate the difference is at the
  rounding level: for `R = 1e-14`, `P_0 = 1e3 I` the mean error against
  the exact solution went from `4.2e-16` to `7.4e-16`, and the smoothed
  covariance error from `7.7e-13` to `1.2e-12`. Other ordinary steps are
  bit-identical. `normal_inverse_gamma_update` differs from the old value
  by at most `4.1e-16` (relative) on ordinary data (156 of 200 calls
  identical). `beta_binomial_pmf` differs by at most `8.3e-14` (relative)
  on 270 ordinary calls (11 identical), because the old value was less
  accurate.
- New refusals: `rts_smoother` for a predicted covariance with a negative
  eigenvalue beyond rounding or a cross-covariance outside the range;
  `truncated_svd` for a rank beyond the numerical rank;
  `beta_binomial_pmf` for a non-integer, `bool` or non-finite count (an
  infinite `sample_size` returned `nan`).
- Cost: the screened steps (ratio below `1e-6`) invert the predicted
  covariance; the smoother runs an eigendecomposition only where the
  Cholesky solve fails.
- Not changed: the loss from a very diffuse prior is not removed. It
  arises in the prediction `F P F' + Q`, before the update, and needs an
  exact diffuse initialisation. After this change `P_0 = 1e30 I` returns a
  log-likelihood of `-75.10952750830154` for an exact `-75.36338869540738`
  (mean off by `2.4e-3`, covariance by `1.3e-2`), the same order of error
  as before, and a warning; `P_0 = 1e12 I` is unchanged and warns.
  Smoothing after a degraded forward pass is refused where the prediction
  is numerically singular (`P_0 = 1e30 I`, as before this change; the
  solve on the range alone would have returned a smoothed covariance off
  by `7.4e14`, relative) and warned about otherwise: for `P_0 = 1e12 I`
  the smoothed covariance is off by `8.2e-4` while the filtered one is off
  by `1.4e-7`. The extended and
  unscented filters do not compute the ratio or use the information form.
  The particle filter is not made robust, only reported: the log-likelihood
  of the `R = 1e-8` run is unchanged. The rank guard does not cover ranks
  inside the numerical rank: for `k = 6` of the condition-`1e20` matrix the
  solution is still returned, with a relative error of `1.3e-3`.
  `split_rhat` and `effective_sample_size` on constant chains, and a
  random-walk Metropolis chain that misses a mode, were not touched.

## Verification

References are the exact joint-Gaussian solution in 80-digit mpmath (a
rational construction where the inputs allow it), exact rational
arithmetic for the conjugate update, and 80-digit mpmath log-gamma values
for the beta-binomial mass. "Before" is the tree without these changes.

| Check | Before | After |
|---|---|---|
| Kalman, `P_0 = 1e30 I`: log-likelihood (exact `-75.36338869540738`) | `-75.1338795182768`, no report | `-75.10952750830154`, `KalmanConditioningWarning` |
| Same: filtered mean and covariance error | `2.6e-3`, `1.3e-2` | `2.4e-3`, `1.3e-2` |
| Same: smoother | refused at step 2 | refused at step 2, with the degraded steps named |
| `P_0 = 1e12 I`: log-likelihood error, smoothed covariance error | `3.5e-6`, `8.2e-4`, no report | `3.5e-6`, `8.2e-4`, warning, `degraded_steps = (2,)`, and a warning from the smoother |
| `R = 1e-30`: filtered covariance error | `1.4e-2` | `4.7e-16` |
| Same: smoothed covariance error | `6.3e-2` | `2.1e-15` |
| `R = 1e-12`: filtered covariance error | `7.7e-17` | `7.7e-17` (unchanged) |
| Singular `P_0 = diag(1, 0)`, `Q = 0` smoother | refused at step 3 | covariance error `3.3e-16`, mean `5.7e-17` |
| Particle filter, `R = 1e-8`, ESS per step | `[1, 1, 200, 1, 1, 1]`, no report | same values; warning and `degenerate_steps = (1, 2, 4, 5, 6)` |
| 65 ordinary runs (24 grid cases, 40 random models, 1 particle run), hex floats | reference | 64 identical; one differs (`R = 1e-14`, `P_0 = 1e3 I`, information form) |
| Warning threshold, `R = 0.5`, `P_0 = pI`, `p = 1e7`, `1e8`, `1e12` | not available | covariance error `1.0e-11` (silent), `2.0e-10`, `1.4e-7` (warned) |
| `truncated_svd`, `8 x 8`, condition `1e20`, `k = 7`, `k = 8` | returned, errors `3.08`, `1.04` | `ValueError`, numerical rank 6 |
| Same, `k = 6` | returned, error `1.3e-3` | returned, error `1.3e-3` |
| 116 ordinary `truncated_svd` solutions | reference | all 116 identical |
| `normal_inverse_gamma_update`, offset `1e12`, three prior weights | `2.13e-6`, `1.25e-5`, `1.42e-9` | `0`, `6.0e-17`, `8.5e-17` |
| Same, offset `1e15` | `1.97e-2`, `1.16e-13`, `2.37e-2` | `7.0e-17`, `1.0e-17`, `8.4e-17` |
| `_log_beta_binomial` at `(1e11, 1e12, 1, 1)` | `1.79e-3` | `9.2e-16` |
| Same at `(0, 1e12, 1e-300, 1e-300)` | `1.82e-3` | `5.5e-14` |
| Same at `(1e12, 1e12, 0.5, 0.5)` | `9.58e-4` | `8.0e-16` |
| Same at `(10, 16, 8e11, 7e10)` | `1.61e-3` | `4.6e-15` |
| Same at `(1, 2, 1e15, 1e-5)` | `1.85` | `9.1e-15` |
| `beta_binomial_pmf`, 600 seeded cases against the bound | 590 evaluated, 10 raised, 204 outside the bound | 600 evaluated, 0 raised, 0 outside, worst `0.026` of the bound |
| `beta_binomial_pmf(1, 1, 10, 2.5)`, `(1, 1, 10, True)` | `0.0909090909090909`, `0.09090909090909106` | `ValueError` |
| `beta_binomial_pmf(2, 3, inf, 0)` | `nan` | `ValueError` |
| `tests/test_assurance_kalman_conditioning.py` | collection error (new names) | 21 passed |
| 14 test files that call a smoother, with `KalmanConditioningWarning` turned into an error | not run | 283 passed, 49 subtests |
| `tests/test_assurance_inverse_bayes.py` | 49 failed, 7 passed, 106 subtests (before the test of counts that are not finite was added) | 11 passed, 158 subtests |

Dependent test files run one at a time on the new code: `test_kalman_score`
19 passed (19 subtests), `test_filter_consistency` 25 passed,
`test_particle_extensions` 14 passed (7 subtests), `test_uq7_filtering` 20
passed, `test_state_space_information` 16 passed, `test_regularization` 25
passed (19 subtests), `test_uq_gum_bayes` 16 passed. Two tests of
`test_particle_extensions` run a bootstrap filter on informative data and
now emit `ParticleDegeneracyWarning`; they still pass.

## References

- [REF-KALMAN-1960] and [REF-SARKKA-2013] for the filter, with
  [EQ-FILT-KF-002] for the update, [EQ-FILT-KF-003] for the Joseph form and
  [EQ-FILT-RTS-001] for the smoother.
- [REF-SIMON-2006] for the information form of the update.
- [REF-HIGHAM-2002] for the rounding analysis of a difference of nearly
  equal quantities, and [REF-GOLUB-VANLOAN-2013] for the eigendecomposition
  and the numerical rank.
- [REF-DOUCET-JOHANSEN-2011] and [REF-GORDON-SALMOND-SMITH-1993] for the
  bootstrap particle filter and the effective sample size
  ([EQ-FILT-PF-002]).
- [REF-HANSEN-2008] and [EQ-INV-REG-006] for the truncated SVD.
- [REF-JCGM-101-2008] and [EQ-MEAS-GUM-021] for the conjugate update.
- [REF-LOADER-2000] and [EQ-NUM-STIRLING-001] for the Stirling form of the
  gamma function and its saddle-point prefactors; [EQ-MEAS-VOI-005] for the
  beta-binomial mass.
- ADR-0479 and ADR-0481 for the severity scale and the rescaling used
  elsewhere in the library.
