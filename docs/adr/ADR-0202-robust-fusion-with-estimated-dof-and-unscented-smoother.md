# ADR-0202: Robust fusion with estimated degrees of freedom and the unscented smoother

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 11 of the measurement roadmap lists two open items for fusion:
robust fusion of correlated readings whose Student-t error has estimated
degrees of freedom (the existing `measurement.inference.profile_likelihood_sbc.robust_fusion`
takes independent errors and a fixed `nu`), and a smoother for nonlinear
state-space models (the existing `measurement.estimation.multirate_fusion.rts_smoother` is
linear). The package `inverse.filtering` has an unscented Kalman filter and a
smoother for its output, but it sits in layer 6 and `measurement` (layer 5)
may not import it.

## Decision

1. **New module `measurement.estimation.unscented_smoother` (layer 5)**, standard
   library only: `unscented_rts_smoother` runs the additive-noise unscented
   Kalman filter (Algorithm 3.15 of the course booklet of Särkkä, 2012) and
   the unscented Rauch-Tung-Striebel smoother as printed in Algorithm 4.3
   (the sigma points of the filtered distribution are propagated again in the
   backward pass); `unscented_weights` gives `lambda` and the weights of
   Equations (3.99) and (3.101); `UnscentedSmoothed` holds the filtered,
   predicted and smoothed moments, the gains and the log-likelihood
   [EQ-MEAS-FUS-030]. Maps take the state only; a missing observation is a
   prediction-only step; an indefinite covariance is refused, not repaired.
2. **New module `measurement.estimation.fusion_student_t` (layer 5)**:
   `student_t_fusion` fuses independent blocks of correlated readings
   `z_j = A_j x + e_j` with `e_j ~ t_nu(0, s R_j)` and known `R_j`, by
   conditional expectation-maximization on the scale mixture: weights
   `E[w_j] = (nu + n_j) / (nu + delta_j)`, weighted generalized least squares
   for `x`, an optional closed form for the scale `s`, and the
   degrees-of-freedom step by bisection on `log(nu/2) - psi(nu/2) + 1 + c`
   [EQ-MEAS-FUS-031], [EQ-MEAS-FUS-032]; the covariance of `x` is the inverse
   expected information with the factor `(nu + n_j) / (nu + n_j + 2)`
   [EQ-MEAS-FUS-033]. `student_t_log_likelihood` is the marginal
   log-likelihood, `independent_blocks` builds one-reading blocks for
   independent laboratories, `solve_dof_equation` is the one-dimensional
   step. The module is not named `robust_fusion`, which would shadow the
   function of that name exported by the package.
3. **Honest limits.** One weight scales a whole block, so one block cannot
   flag a single reading: its estimate is the generalized-least-squares one
   whatever `nu`. Errors correlated between blocks, per-reading mixing
   weights inside a correlated block (no closed-form marginal) and missing
   readings are not provided. When the likelihood is flat in `nu` (near-
   Gaussian data) the iteration runs to its limit, reports
   `converged = False` and returns a large `nu`; a `nu` that reaches its
   upper bound is flagged `gaussian_limit`.

## Consequences

- The smoother duplicates, for layer reasons, the sigma-point code of
  `inverse.filtering.extended`; the two agree to rounding (below).
- The location covariance ignores the estimation of `nu` and `s` (they are
  orthogonal to the location for a symmetric density) and is asymptotic in
  the number of blocks; with a handful of blocks `nu` is weakly determined.
- Not started: non-additive and augmented unscented forms, time-dependent
  maps, the cubature smoother, errors correlated across blocks, and a
  profile-likelihood interval for `nu`.

## Verification evidence

`tests/test_measurement_fusion_robust.py` (no stored fixture exists for
these two additions; every number is a closed form or an independent route,
the test names start with `wp11f`):

- Weights of Equations (3.99) and (3.101) recomputed at relative 1e-12.
- Scalar random walk, one observation 2: filtered 4/3 and 2/3, gain 1/2,
  smoothed 2/3 and 2/3, log-likelihood from the closed form, at 1e-12.
- Linear 2-state model, 25 steps: equal to `measurement.estimation.multirate_fusion.rts_smoother`
  within 1.2e-15 (means) and 5.0e-16 (covariances), tested at 1e-10.
- Pendulum with a sine observation, 30 steps: equal to
  `inverse.filtering.unscented_kalman_filter` plus `inverse.filtering.rts_smoother` within
  0.0 (means), 2.8e-17 (covariances) and 3.6e-15 (log-likelihood).
- 60 seeded runs of 40 steps (4800 components): pooled RMSE filter 0.14756,
  smoother 0.05597 (less than half); 95 per cent coverage 0.9402 (filter),
  0.9606 (smoother); a missing step is prediction only; smoothed variances do
  not exceed filtered ones.
- Degrees-of-freedom root: residual below 1e-11 for `c = -1.05 .. -10`,
  roots decrease with `c`, clamps at both ends.
- Six laboratories at fixed `nu = 4`: 10.015944707 against
  `inference_ext.robust_fusion` 10.015944707 (difference 4e-11).
- 16 blocks of three correlated readings from `t_3` (seed 6), scale
  estimated: `mu = 1.34172`, `nu = 4.4058`, `s = 0.45490`, log-likelihood
  -53.8178; a 21 x 25 x 21 grid on `(mu, nu, s)` scored with an independent
  likelihood has its maximum at the EM estimate; the numerical scores vanish
  to 2e-5; the estimating equations for `mu` and `s` hold to 1e-7 and 1e-6.
- Eight laboratories, one at 10.6, (mu, nu) grid: EM `nu = 1.1398`, estimate
  10.01531 (generalized least squares 10.08001), outlier weight 0.00996.
- `nu = 1e9` equals `gls_fusion` on the stacked readings (estimate 1e-9,
  covariance 1e-7 relative); one block equals generalized least squares at
  `nu = 1`; an outlying block is down-weighted in a two-parameter line fit.
- 400 blocks of two correlated readings from `t_5`: `nu = 4.0600`.
- Five blocks from `t_4`, 1200 simulated fits: variance of the estimate
  0.17088 (Monte Carlo standard error 0.00698) against the formula 0.16241
  and the Gaussian 0.12632.

References: [REF-SARKKA-2012-BOOKLET], [REF-RAUCH-TUNG-STRIEBEL-1965],
[REF-JULIER-UHLMANN-2004], [REF-LANGE-LITTLE-TAYLOR-1989],
[REF-DEMPSTER-LAIRD-RUBIN-1977].
