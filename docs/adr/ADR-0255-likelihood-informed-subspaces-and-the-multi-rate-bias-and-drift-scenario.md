# ADR-0255: Likelihood-informed subspaces and the multi-rate bias and drift scenario

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

The fusion code of `measurement` combines readings of one quantity, smooths a
linear-Gaussian state-space model and fuses sensors at their own times
(`measurement.estimation.fusion`, `measurement.estimation.consistency`, `measurement.estimation.multirate_fusion`).
Two questions were open. First, for a linear-Gaussian inverse problem with
a prior, which directions of the parameter vector do the data actually
inform, how good is a low-rank posterior that keeps only some of them, and
how well does the posterior mean resolve each parameter? `inverse` has a
likelihood-informed subspace for nonlinear problems with operators
(`inverse.function_space.subspaces`), but `measurement` (layer 5) cannot import
it, and it gives no error of the truncated covariance as a function of the
rank. Second, a fast sensor whose bias drifts slowly, read together with a
reference that is read only every few fast readings, is a common arrangement
that had no model: the sensor alone cannot separate the quantity from its bias.

No source was read for this change. The formulas are derived here and checked
by independent dense routes in the tests. The existing reference entries for
the low-rank update and the likelihood-informed subspace are named as the
general references of the construction, and the statement that the
construction follows them was not re-derived from the printed papers.

## Decision

1. **New module `measurement.inference.likelihood_subspace` (layer 5)**, standard
   library only (the Jacobi eigensolver of `numerics.linalg`), exported from
   `uncertis.measurement`:
   - `likelihood_informed_subspace_linear(forward, noise_covariance,
     prior_covariance, prior_mean)` returns a `LikelihoodInformedSubspace`:
     the eigenpairs of `H v = lambda Gamma^-1 v` with `H = G' Sigma^-1 G`
     from the prior-preconditioned Hessian, in descending order
     [EQ-MEAS-FUS-070];
   - `posterior_covariance(rank)` is `Gamma` minus the update of the leading
     directions, the full posterior at rank `n`; `posterior_mean(data, rank)`
     uses it as the gain [EQ-MEAS-FUS-070];
   - `truncation_error(rank)`, `truncation_errors()` and `rank_for_forstner`
     give the trace, the largest relative eigenvalue and the
     Foerstner-Moonen distance of the truncated covariance
     [EQ-MEAS-FUS-071];
   - `averaging_kernel(rank)` and `resolution(rank)` give `I - Gamma_r
     Gamma^-1` and its diagonal [EQ-MEAS-FUS-072].
2. **New module `measurement.estimation.bias_drift` (layer 5)**, exported from
   `uncertis.measurement`: `BiasDriftModel` holds the quantity and bias
   random-walk rates, the two noise variances and the prior;
   `fuse(...)` runs `measurement.estimation.multirate_fusion.async_fusion` on the augmented
   state `(x, b)` and returns the smoothed and the filtered moments and the
   log likelihood (`BiasDriftFusion`); `simulate(...)` draws a seeded record;
   `ignoring_drift()` is the same model with a constant bias
   [EQ-MEAS-FUS-073].
3. **The low-rank mean is not claimed to be optimal.** `posterior_mean` at
   rank `r < n` substitutes the truncated covariance for the posterior
   covariance in the gain; no optimality property of that map is asserted.
4. **Covariances are checked, not repaired.** A prior or noise covariance that
   is asymmetric or not positive definite is refused. The dimension is limited
   to 200 because the eigensolver is cubic and pure Python.
5. Nothing existing is changed.

## Consequences

- The truncation measures are exact for the linear-Gaussian problem; they say
  nothing about a nonlinear forward map, where the Hessian changes with the
  parameter (use the averaged Gauss-Newton subspace of `inverse`).
- The preconditioned Hessian is formed as `B' B`, which squares the condition
  number of the whitened forward map; eigenvalues below about 1e-15 times the
  largest are rounding noise (the null direction of a rank-deficient map comes
  out as 5e-16 in the example) and the covariance is unaffected at the
  tolerances of the tests.
- The bias model is a random walk, so its variance grows without bound
  between references; a mean-reverting or trending bias is not covered, and
  the noise variances and rates are taken as known.
- The coverage of the bias estimate is calibrated only if the drift rate is
  right; it falls to 0.313 when the drift is ignored (below).
- One Kalman fusion of a record of 40 fast ticks and 4 reference readings
  takes about 11 ms.

## Verification evidence

`tests/test_measurement_lis_bias_drift.py` (21 tests, about 15 s). No roadmap
fixture covers this package, so no `FX-` identifier is used; the oracles are
named in the test module.

- Full-rank posterior against the direct inverse of `H + Gamma^-1`: largest
  difference 4.4e-16 (3 x 4 forward map of rank 3, entries up to 0.464);
  seeded 12 x 7 problem 2.5e-15 at rank 12 and 2.2e-15 at rank 7 (limit 1e-10).
  Eigenvalues 83.543, 3.8836, 6.232e-4, 5.1e-16.
- `H v = lambda Gamma^-1 v`, `v' Gamma^-1 w = delta`, `sum lambda = tr(Gamma H)`
  and `sum ln(1 + lambda) = ln det Gamma - ln det Gamma_post`: 1e-10.
- Diagonal problem, `lambda_i = g_i / s2` and resolution `g_j / (g_j + s2)`:
  1e-12.
- Posterior mean against the normal equations at full rank: 1e-10; the rank-0
  mean against its closed form: 1e-10; mean squared error over 3000 seeded
  draws 0.9883 against `tr(Gamma_post) = 0.9947` (standard error 0.0164).
- Truncation error against dense matrices (trace of the difference, the
  largest generalized eigenvalue and the root of the sum of squared logarithms
  of the generalized eigenvalues of `(Gamma_r, Gamma_post)` from Cholesky
  factors), 1e-9: (rank, trace, relative Loewner, Foerstner distance) = (0,
  3.505, 83.54, 4.712), (1, 0.4773, 3.884, 1.586), (2, 2.85e-4, 6.23e-4,
  6.23e-4), (3, 1.9e-16, 5.1e-16, 5.1e-16), (4, 0, 0, 0); the difference
  matrix is nonnegative definite (smallest eigenvalue at least -1e-12).
- Averaging kernel equal to `I - Gamma_post Gamma^-1` and to `Gamma_post H`
  (1.7e-15), to the dense `I - Gamma_r Gamma^-1` at ranks 0 to 3 (1e-10) and
  to the response of the posterior mean to noise-free data (1.3e-14);
  resolutions 0.869, 0.471, 0.278, 0.166 (trace 1.784).
- Bias and drift model against the dense Gaussian conditioning of all states
  on all readings with one stacked covariance, largest differences in the
  means, covariances and relative log likelihood: 6.2e-15, 4.8e-14, 1.1e-14
  (24 regular ticks, reference every 6), 3.3e-15, 1.7e-14, 1.3e-15 (14
  irregular times, offset reference, initial time 2) and 4.8e-15, 3.0e-14,
  3.3e-15 (both rates zero); limit 1e-10. Closed form for constants with
  fast readings only: 1e-12.
- Reference anchoring: bias variance at the end of 40 ticks 0.0114 with a
  reference every 10 and 0.220 without it.
- Seeded coverage, 300 records of 40 fast ticks (`q_x = 4e-4`, `q_b = 4e-3`,
  `r_f = 0.04`, `r_r = 0.0025`): the 95 % interval of the filtered bias covers
  in 0.963 and that of the quantity in 0.957 (standard error 0.013, limit four
  standard errors), the mean squared standardized bias error is 0.900 (limit
  4 sqrt(2/300) = 0.33); ignoring the drift covers in 0.313 and its root mean
  squared bias error is 0.210 against 0.105; the quantity's root mean squared
  error is 0.0514 against 0.0393. A separate run of 2500 records of 40 ticks
  gave coverage 0.946 and 0.944 and a mean squared standardized error 1.005.
