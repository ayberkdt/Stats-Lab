# ADR-0362: Posterior covariance of quantities of interest from operator actions

- Status: Accepted (experimental)
- Date: 2026-12-04

## Context

A linear(ized) Gaussian inverse problem `y = A x + eps`, `x ~ N(mu, P P')`
has the posterior covariance `C_post`, an `n x n` matrix. Decisions usually
depend on a handful of linear quantities `G x` (a regional mean, a point
value, a flux), and the object that is needed is the `q x q` matrix
`G C_post G'` with its cross covariances. The library already had the parts:

- `inverse.linear_gaussian_posterior` builds the dense posterior and its
  `predictive` method costs `q` covariance actions of an `n x n` object;
- `inverse.low_rank_posterior` and `inverse.matrix_free_lis` give the leading
  eigenpairs of the prior-preconditioned Hessian `K'K`, `K = W A P`, and the
  documentation says only that the smallest retained eigenvalue is "an
  indicator, not a certified error bound";
- `numerics.linalg.conjugate_gradient` solves an SPD system from `matvec` alone, reports
  a recomputed true residual and stops with reason `"breakdown"` on a
  non-positive curvature.

Nothing combined them into a QoI covariance with accounting of solves, residuals
and truncation. The package `inverse` already has the whitened form, so this
change reuses it (`_whitened_operator`, `_require_noise`,
`_resolve_prior_factor`, `LowRankGaussianPosterior`, `MatrixFreeLIS`,
`conjugate_gradient`, `CountingOperator`) and adds one module.

## Decision

`uncertis.inverse.gaussian.qoi_covariance` adds four public names.

1. **`qoi_posterior_covariance`** (exact route). In whitened coordinates
   `x = mu + P z` the posterior covariance of `z` is `(I + K'K)^-1`
   (EQ-INV-LG-003). With `b_i = P' g_i`, the QoI covariance is
   `B' (I + K'K)^-1 B` (EQ-INV-LG-010). One CG solve per row on `I + K'K`
   (eigenvalues at least one, so the prior is the preconditioner; the existing
   `conjugate_gradient` has no preconditioner argument and none is needed).
   Only actions of `A`, `A'`, `P`, `P'`, `G'` and the noise whitening are
   applied. The result carries the CG iterations and stop reasons, the true
   relative residual of every solve recomputed from the returned solution, the
   number of applications of `I + K'K` and the counts of `A`, `P` and `G`.
   An optional new-noise covariance gives the predicted measurement covariance
   in a field of its own; the latent matrix is always reported unchanged.
2. **`qoi_low_rank_covariance`** (truncated route). It takes a
   `LowRankGaussianPosterior` or a converged `MatrixFreeLIS` and returns
   `C_lr = B'B - sum_k s_k (B'v_k)(B'v_k)'`, `s_k = lambda_k/(1+lambda_k)`
   (EQ-INV-LG-007), with the rank, the smallest retained eigenvalue, the
   largest eigenpair residual and a bound of the omitted part.
3. **Truncation bound (derived here, EQ-INV-LG-011).** Let `K'K = sum_k lambda_k
   v_k v_k'` with a complete orthonormal set and `lambda_1 >= lambda_2 >= ...`.
   Since `1/(1+lambda) = 1 - s(lambda)`, `(I + K'K)^-1 = I - sum_k s_k v_k v_k'`.
   If the retained pairs are the exact leading `rho` pairs, then
   `Sigma_lr - Sigma = sum_{k>rho} s_k v_k v_k'`, which is positive
   semidefinite. The function `s` increases with `lambda`, so `s_k <= tau =
   s(lambda_rho)` for `k > rho`, and `sum_{k>rho} v_k v_k' = I - V V'`. Hence
   `0 <= Sigma_lr - Sigma <= tau (I - V V')` in the positive semidefinite
   order, and congruence with `B` gives
   `0 <= C_lr - C <= tau B'(I - V V')B`. The diagonal of the right side is
   reported as `variance_error_bound`. The statement
   needs the retained pairs to be the leading eigenpairs. For pairs from an
   iterative solver it is not established, and a small residual does not
   establish it: a residual shows that a pair is close to some eigenpair, not
   that no larger eigenvalue was missed, and Lanczos from one start vector can
   miss a repeated one (counterexample in the tests: eigenvalues 5, 5, 0.9^k,
   rank 2, excess 0.788 against a reported bound of 0.473, residual 6.7e-4).
   No bound for approximate pairs is derived. `max_residual_norm` is reported
   as a diagnostic, not as a certificate.
   **Accuracy of the exact route (derived here).** Solve `i` stops with true
   residual `||r_i|| <= 10 tol ||b_i||`. The error of `w_i` is `H^-1 r_i` with
   `H = I + K'K >= I`, so `|Delta C_ij| = |b_j' H^-1 r_i| <= ||b_j|| ||r_i||
   <= 10 tol sqrt(C0_ii C0_jj)` with `C0 = G C0 G'`, the reported prior
   covariance. Relative to a small posterior entry the error can be larger,
   by up to `1 + lambda_max(K'K)`.
4. **Refusals.** `q = 0`, a `qoi` whose width differs from `n`, noise or prior
   dimensions that disagree, a non-positive or non-finite tolerance, a
   `new_noise` of the wrong size or not positive definite, a CG solve that stops
   on a non-positive curvature (a wrong adjoint can produce this; a transpose scaled by 2 gives an SPD
   precision and a wrong matrix without any error, so check an operator pair
   with `numerics.linalg.adjoint_test`), does
   not converge, or whose true relative residual exceeds ten times the
   tolerance. A `MatrixFreeLIS` that is not converged, retains no direction or was built
   from more than one Jacobian (`point_count > 1`, an averaged Hessian that is
   not one posterior) is refused for the low-rank route (the bound needs `lambda_rho`). No unconverged
   value is returned.

New names are experimental. Not covered: nonlinear posteriors beyond
Gauss-Newton (a Jacobian wrapped by `jvp_vjp_operator` gives the linearized
posterior at one point), sampling comparisons and differentiable design.

## Consequences

- `G C_post G'` for `q <= 5` at `n = 4000` costs about `q` times 50 CG
  iterations; no `n x n` array exists (benchmark below).
- The bound is valid but loose when the omitted eigenvalues are far below
  `lambda_rho`: with `lambda = (2/3, 0)` of the AF-05 case at rank 1, the
  reported bound is 0.4 for two quantities whose actual excess is 0. It is
  built from `lambda_rho` and the part of `B` outside the retained subspace,
  not from the true omitted spectrum, which is unknown to the routine.
- A solve with a zero right-hand side (a quantity outside the range of a rank
  deficient prior) is reported with stop reason `zero_rhs` and variance 0.
- `KrylovResult.converged` rests on the recursive residual only. The new
  routine adds the true-residual check itself; `conjugate_gradient` is not
  changed.
- Register `uncertis.inverse.gaussian.qoi_covariance` as experimental in
  `MODULE_STABILITY`; `docs/api-signatures.json` then labels the four names
  experimental.

## Verification evidence

Commands run from the worktree with `PYTHONPATH="src;tests"`:

- `python -m unittest test_qoi_covariance`: 24 tests OK on Python 3.12 (Windows),
  on Python 3.11.15 (Windows) and in a `python:3.12-slim` container.
- `python -m pytest tests/test_documentation_contract.py tests/test_architecture.py
  tests/test_stability.py tests/test_api_reference.py -q -p no:cacheprovider`:
  16 passed. The container run of the first three modules: 14 tests OK.
- References are independent routes: the data-space formula
  `C0 - C0 A' S^-1 A C0` in exact `Fraction` arithmetic (7 x 6 case, rank
  deficient 6 x 3 prior), the AF-05 closed forms, an eigendecomposition of the
  dense `K'K` made in the test, and, for `n = 1000`, the data-space formula in
  plain lists with `m = 40` sensors. The existing dense `predictive` is a
  second route for the predicted covariance.
- Low rank at every rank 1 to 6 on the small case: the error of each QoI
  variance is at least 0, at most the reported bound and non-increasing in the
  rank, with exact eigenpairs and with Lanczos pairs; the matrix `bound -
  error` is positive semidefinite; at rank 6 the matrix equals the exact one.
- Larger case (`n = 1000`, `m = 40`, `q = 4`, Brownian prior, Gaussian blur):
  the operators are wrapped in a sentinel that raises when a unit vector is
  applied. It catches exact unit-vector probes of `A` and `P` (so of
  `I + K'K`), not scaled or random probes or dense lists built another way; it
  is shown to fire on `numerics.linalg.materialize`. The evidence for memory is the
  `tracemalloc` peak of the benchmark (2.08e6 bytes at `n = 4000` against
  1.28e8 for one `n x n` float array), which is not a test. Four solves took 56, 53, 53 and 51 iterations and
  221 applications of `I + K'K` in the benchmark; ranks 8, 16 and 24 give
  excess variances inside their bounds and shrinking with the rank.
- Mutations of the new module, each run against the test file: halving `tau`
  fails 16 tests, flipping the sign of the truncation term fails 22, removing
  the true-residual check fails 1, removing the breakdown refusal fails 1.
- `python benchmarks/qoi_covariance.py` (one run, this machine, Windows 11,
  Python 3.12.1; stored in `benchmarks/results/qoi_covariance.json`):

  | n | exact route, seconds | applications of `I + K'K` | largest true relative residual | peak traced bytes | one `n x n` float array, bytes | largest difference from the data-space reference |
  |---|---|---|---|---|---|---|
  | 1000 | 0.26 | 221 | 9.5e-11 | 0.49e6 | 8.0e6 | 8.1e-15 |
  | 2000 | 0.51 | 214 | 7.6e-11 | 0.97e6 | 3.2e7 | 1.9e-14 |
  | 4000 | 1.13 | 210 | 8.6e-11 | 2.08e6 | 1.28e8 | 4.3e-14 |

  Low rank at `n = 4000`: rank 8, 16, 24 and 40 have a largest variance excess
  of 9.4e-3, 1.9e-3, 4.9e-4 and 1.4e-15 against bounds of 1.3e-2, 5.7e-3,
  4.2e-3 and 3.6e-3. The bound held in all 12 cases.
