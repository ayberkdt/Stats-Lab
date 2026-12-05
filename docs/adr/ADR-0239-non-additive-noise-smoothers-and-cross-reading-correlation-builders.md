# ADR-0239: Non-additive noise in the cubature and unscented smoothers and cross-reading correlation builders

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

The cubature, fifth-degree cubature and unscented filters and smoothers of
the measurement slice assume noise that enters additively,
`x_k = f(x_(k-1)) + q_k` and `y_k = h(x_k) + r_k`. Many measurement models
have noise inside the map (a gain that fluctuates, a scale that grows with the
state). The fusion code also offers one correlation structure across
sensors, the common-mode model of `measurement.estimation.fusion_correlated`; readings
taken along a line, a plane or a time axis need a correlation that decays with
distance or with the index. Work package 11 lists both as not started.

## Decision

1. **New module `measurement.estimation.augmented_smoother` (layer 5)**, standard
   library only, importing the additive modules without editing them:
   - `gaussian_rule` and `GaussianRule`: unit points and weights of the
     third-degree cubature, unscented and fifth-degree rules
     [EQ-MEAS-FUS-060];
   - `augmented_transform`: mean, covariance and state cross-covariance of
     `y = g(x, z)` for `z ~ N(0, Q)` [EQ-MEAS-FUS-060];
   - `non_additive_kalman_filter` and `non_additive_rts_smoother` for
     `x_k = f(x_(k-1), q)` and `y_k = h(x_k, r)`, returning the existing
     `CubatureFiltered` and `CubatureSmoothed` [EQ-MEAS-FUS-061].
2. **Two ways of placing the rule on the augmented vector.** `scheme="joint"`
   is the form printed in Algorithms 3.14, 3.16, 3.28, 4.4 and 4.9 of the
   booklet of Sarkka (2012): one rule of dimension `n + n_q` on
   `diag(P, Q)`. `scheme="product"` (the default, derived here) gives the state
   and the noise a rule each and uses all pairs, with the covariance weight
   `Wc_i V_j + W_i Vc_j - s W_i V_j`. It reproduces the additive filters and
   smoothers exactly for every nonlinear drift, which the joint form cannot.
3. **New module `measurement.inference.correlation_builders` (layer 5)**:
   `exponential_decay_covariance` and `exponential_correlation`
   [EQ-MEAS-FUS-062], `ar1_index_covariance` and `ar1_correlation`
   [EQ-MEAS-FUS-063]. The joint covariance is `D C D + diag(v)` in the
   stacking order of `correlated_gls_fusion`, checked positive definite by a
   Cholesky factorization and refused otherwise.
4. Source status: the joint scheme and the recursions are read from the text
   extraction of the booklet (Algorithms 3.14, 3.16, 3.28, 4.4, 4.9; page
   images were not rendered); the product scheme and both correlation
   structures are derived here. The positive definiteness of the exponential
   kernel in every dimension and the tridiagonal inverse of the AR(1)
   correlation are classical statements that were not read; the code does not
   depend on them and the tests verify the matrices independently.

## Consequences

- Noise must be Gaussian with zero mean and the maps may not depend on time;
  a covariance that loses positive definiteness is refused, not repaired.
- With `beta != 0` the unscented rule weights its centre point more heavily
  in the covariance sum, so the variance of an interaction such as `x q` is
  biased (0.427 against 0.667 for `x (1 + q)` at `beta = 2`); the additive
  reproduction is unaffected, and `(alpha, beta, kappa) = (1, 0, 0)` is exact.
- The product scheme costs the product of the two rule sizes in map
  evaluations (for the fifth-degree rule `(2 n^2 + 1)(2 n_q^2 + 1)`).
- The Gaussian approximation is not exact for a strongly nonlinear model;
  the error against a grid is reported below, not claimed away.
- Cubature rules of degree above five, a time-dependent map, a non-Gaussian
  noise, per-reading weights that do not depend on the order of a correlated
  block and builders for a covariance that is not stationary in position or
  index remain open.

## Verification evidence

`tests/test_measurement_augmented_correlation.py` (no roadmap fixture; test
names start with `wp11i`):

- Additive reproduction: on a 30-step pendulum with a sine observation and one
  missing reading, the augmented smoother with `f + q` and `h + r` equals the
  additive cubature, fifth-degree cubature and unscented smoothers; largest
  differences of smoothed means 1.8e-15, 1.8e-15 and 4.9e-15 (8.0e-15 for
  `alpha = 0.7`, `beta = 2`, `kappa = 1`), of smoothed covariances 1.0e-16,
  3.7e-16, 2.0e-16 (1.7e-15), of gains 3.9e-14, 8.4e-14, 8.8e-14 (6.4e-14),
  log-likelihoods equal at 1e-12 relative. A process noise of one component and
  an observation noise of two components equal the additive covariances
  `diag(0, 4e-4)` and `R_1 + R_2 + 2 R_12` at 1e-12.
- The joint scheme differs from the additive filter on the nonlinear pendulum
  (largest filtered-mean difference 1.7e-3), as stated.
- Linear models: with a two-dimensional process noise and observation noise,
  all three rules and both schemes equal a dense Gaussian conditioning of
  `x_0 .. x_4` on four readings (largest differences 1.3e-15 in the means,
  8.9e-16 in the covariances) and the linear Kalman filter with the
  Rauch-Tung-Striebel smoother (dense against the smoother: 9.4e-16 and
  8.6e-16); the filtered means equal the Kalman filter to 1e-10.
- Rules: weights sum to one and the points have unit second moment; `y = x
  (1 + q)` with `m = 0.7`, `P = 0.4`, `Q = 0.3` has mean 0.7, variance 0.667
  and cross-covariance 0.4 exactly for the cubature, fifth-degree and
  `(1, 0, 0)` unscented product rules (the default unscented rule gives
  0.427); `(x q)^2` has mean 0.267, the product rule and the joint fifth-degree
  rule give 0.267, the joint third-degree rule 0.147.
- Nonlinear scalar model with state-dependent noise scales, five seeded
  readings, against the exact smoothing densities on a grid (401 points on
  [-4, 4]; a 301-point grid on [-5, 5] agrees to 2.1e-5 in the moments and
  3.4e-6 in the log-likelihood). Stated tolerances: smoothed means within 0.07,
  smoothed variances within 30 % relative, log-likelihood within 0.5. Observed
  (mean error, variance error, log-likelihood error): third degree product
  0.050, 6.3 %, 0.10; fifth degree product 0.051, 8.9 %, 0.089; unscented
  product 0.041, 24.0 %, 0.42; third degree joint 0.045, 14.7 %, 0.27;
  unscented joint 0.046, 13.9 %, 0.25; fifth degree joint 0.051, 8.5 %, 0.092.
  Additive cubature smoothers with the noise scales frozen at the state 0.5,
  1.0 and 1.5 have variance errors of 76 %, 59 % and 153 %.
- Correlation builders: seven unequal positions on a line equal the Markov
  recursion matrix to 1.1e-16; equal spacing equals AR(1) with
  `phi = exp(-d / ell)` to 1.7e-16; AR(1) equals the recursion to 5.6e-17 for
  three values of `phi` and its inverse is the tridiagonal matrix (products to
  1e-12); gapped indices give the sub-matrix of the full matrix; 40 random
  three-dimensional layouts are positive definite (smallest eigenvalue
  0.011) and the AR(1) smallest eigenvalue is at least `(1 - |phi|) / (1 +
  |phi|)`; `phi = +-1`, repeated positions without a nugget and bad shapes
  are refused.
- Coverage of the fused estimate (8 readings of a common quantity, 3000 seeded
  replications, Monte Carlo standard error 0.004): exponential 0.954, AR(1)
  0.952 for the nominal 0.95, variance ratios 1.003 and 1.003; ignoring the
  correlation covers in 0.639 and 0.667.

References: [REF-SARKKA-2012-BOOKLET].
