# ADR-0190: Gain-estimator studies (R-C) and structured covariance (R-E)

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 18 of the measurement roadmap lists research directions. R-C asks
for the bias, variance and cost-normalized error of expected-information-gain
estimators, for the confidence in design rankings, and for comparisons of
nested Monte Carlo and Laplace values against an exact reference. R-E asks for
structured covariance (diagonal plus low rank, block, Toeplitz), the variance of
a linear goal through the structure, and randomized traces with error
estimates. The roadmap's novelty protocol forbids claiming novelty without an
extensive literature search, and none was done for this change.

The pieces mostly exist. `measurement.design.metrology.gain_estimators` already has nested,
contrastive and Laplace estimates of a design's gain with the closed form and
an inner-budget bias study. `numerics.linalg.covariance_like` already has a
diagonal-plus-low-rank covariance with a Woodbury solve and the matrix
determinant lemma, and `numerics.linalg.krylov.hutchinson_trace` the Rademacher trace
estimate with a sample standard error. Block and Toeplitz structures with a
common interface, the Levinson solve, the goal variance and the study
functions of R-C are new here.

The nested-estimator source (R178, Rainforth et al. 2018) was read from a text
extraction of its main paper; the supplement with the proofs was not. It states
a mean squared error of order `1 / N + 1 / M` for a Lipschitz function
(Theorem 1, PDF page 3) and a tighter bound with a `1 / M^2` term for twice
continuously differentiable functions (Theorem 3, bound (8), PDF page 4; its
constants are garbled in the extraction and are not quoted). The logarithm in
the gain does not satisfy those assumptions on `(0, inf)`. Measured slopes are
therefore reported as measurements and set beside the stated orders, not
derived from them.

## Decision

1. **R-C in `measurement.design.metrology.joint_calibration` (layer 5)**, standard library only,
   reusing `estimate_design_information_gain`:
   - `eig_budget_study`: bias, MCSE of the bias, sample variance, mean squared
     error about the closed form and the mean squared error times the
     forward-model evaluations (the cost-normalized error) for each
     `(outer, inner)` budget, for the nested or the Laplace value
     [EQ-MEAS-DES-024];
   - `design_ranking_probability`: the fraction of replications in which the
     estimates order two designs as the closed forms do, with the binomial
     standard error, with independent or common random numbers
     [EQ-MEAS-DES-025];
   - `log_log_slope`: a least-squares slope of a measured error against a
     budget, with its standard error [EQ-MEAS-DES-026].
2. **R-E in the new module `measurement.inference.structured_covariance` (layer 5)**:
   - `diagonal_plus_low_rank` (the existing `numerics.linalg` class behind a common
     factory), `BlockDiagonalMatrix` (blockwise Cholesky) and
     `SymmetricToeplitz` (Levinson solve and log-determinant from the
     prediction-error variances), each with `apply`, `solve`, `log_det`,
     `diagonal` and `to_dense` [EQ-MEAS-COV-001 to EQ-MEAS-COV-003];
   - `goal_variance` (`g' Sigma g` through `apply`), `covariance_trace_estimate`
     (Hutchinson trace of `Sigma` or `Sigma^-1` with the sample standard
     error) and `exact_trace` for a small case [EQ-MEAS-COV-004].
3. **A matrix that is not positive definite is refused**, never regularized: a
   Toeplitz sequence whose reflection coefficient reaches one in magnitude,
   asymmetric or indefinite blocks.
4. **Derived here.** The cost normalization `mse * C`, the ranking probability
   and the log-log slope are definitions made in this change. The Levinson
   recursion and the Woodbury and determinant identities are textbook; the
   section of the matrix text that gives them was not opened, and the code is
   checked against a dense Cholesky and closed forms.
5. **No novelty claim.** Nothing here is asserted to be new.

## Consequences

- Not started: contrastive-bound and multifidelity, quasi-Monte Carlo,
  control-variate and importance-sampling variants of the gain estimator;
  posterior modes and model errors as study axes; nonlinear forward models for
  the Laplace comparator, where it is an approximation and not exact; held-out
  evaluation against the optimizer's curse; deep adaptive design and policies;
  sparse factors, the measurement-source DAG operator, streaming Monte Carlo
  for the covariance, large-case memory and runtime benchmarks, coverage of
  functional summaries and joint regions, and compiled backends for R-E.
- The measured slopes and probabilities hold at the stated budgets, seeds and
  designs. They are not rate theorems.
- The Hutchinson standard error covers the probe sampling only.
- The Toeplitz solve is `O(n^2)`; it is a Levinson recursion, not a fast
  `O(n log^2 n)` solver.

## Verification evidence

`tests/test_measurement_research_estimators_covariance.py` (30 tests), with
fixture IDs in the test names:

- FX-12-EIG-SCALAR: the exact gain 0.8047189562 within half a unit of the
  stored digit; the Laplace value of the linear model equals it to 1e-8 with a
  mean squared error below 1e-16, at twice the evaluations for twice the draws.
- FX-12-EIG-SHARED-OFFSET: exact gains 0.6496414921 (one repeat) and
  0.9521187263 (five repeats). For five repeats, seed 7 and 16 replications
  the nested bias is 5.0721 (MCSE 0.2792) at `(N, M) = (40, 1)`, 0.7627
  (0.1097) at `(40, 4)`, 0.1937 (0.0673) at `(40, 16)` and 0.8401 (0.0574) at
  `(160, 4)`; the identity `mse = bias^2 + var (R - 1) / R` holds to 1e-10; the
  mean squared error times the evaluations is 10758.4, 762.3, 358.2 and
  3020.6; the log-log slope of the bias at `M = 1, 4, 16` is -1.178 (standard
  error 0.109), reported as a measurement. The `1 / M^2` term of the mean
  squared error in Theorem 3 corresponds to a bias of order `1 / M` (slope -1,
  an inference made here); the measured slope is 1.6 standard errors from -1,
  from three budgets only, so it does not contradict that order and does not
  confirm it. At `(40, 4)` and four replications
  the cost-normalized error is 5.1e-21 for the Laplace value and 343.3 for the
  nested estimate.
- Ranking, one repeat against five, nested with `N = 40`, `M = 6`, seed 11 and
  60 replications: probability 0.9167 (MCSE 0.0357) with independent streams
  and 0.9833 (0.0165) with common random numbers; the standard deviation of
  the estimated difference falls from 0.4180 to 0.2975. The Laplace value ranks
  them with probability 1.
- Diagonal plus low rank (order 7, rank 2), block diagonal (orders 2, 3, 1),
  and a Toeplitz damped cosine (order 9): solve, log-determinant and product
  equal the dense Cholesky at 1e-10. AR(1) Toeplitz (`n = 8`, `rho = 0.6`): the
  log-determinant equals the closed form to 1e-12 and the solve reproduces the
  tridiagonal inverse. `(1, 2, 0)` and `(1, 1)` are refused as not positive
  definite.
- Goal variance equals the dense quadratic form at 1e-10 for the three
  structures; the mean of 12 AR(1) values (`rho = 0.7`) equals its closed form
  to 1e-12.
- Hutchinson traces: `tr(Sigma)` 105.704 (standard error 4.694) against the
  exact 104.270 (`n = 40`, 400 probes, seed 21) and the standard error within
  25 percent of the theoretical probe value; `tr(Sigma^-1)` of an AR(1) series
  37.08 (0.2768) against the exact 37 (`n = 30`, 300 probes, seed 5); a
  diagonal covariance is traced exactly; over 200 seeded replications with 40
  probes 93 percent of the Student-t intervals cover the exact trace.
