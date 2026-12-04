# ADR-0424: Gauss-Newton operator and goal-oriented posterior variance, matrix-free

- Status: Accepted (one new experimental module; no existing function changes)
- Date: 2026-12-04

## Context

Fixture MI-41 asks for the posterior variance of a linear goal `q = c'm` of a
Gaussian inverse problem from the Gauss-Newton Hessian
`H = J' Gamma^-1 J + C0^-1`, without a dense Jacobian, without a dense `n x n`
Hessian and without inverting a covariance. A search of `src/probstat/linalg`
and `src/probstat/inverse` found these pieces, which were reused and not
rewritten:

- `linalg.LinearOperator`, `OperatorBase`, `CountingOperator` (operator
  protocol and product counts), `linalg.conjugate_gradient` and
  `linalg.minres`, `linalg.lanczos_eigenpairs`;
- the covariance factors of `linalg.covariance_operators` (`DiagonalCovariance`,
  `DenseCovariance`, `BlockDiagonalCovariance`, `ScaledIdentityCovariance`) with
  their `solve`, `apply` and `factor_operator`;
- `inverse.low_rank_posterior` (Lanczos eigenpairs of the prior-preconditioned
  data-misfit Hessian `K'K`, [EQ-INV-LG-007]) and
  `inverse.qoi_low_rank_covariance` (low-rank goal covariance and its
  truncation bound, [EQ-INV-LG-011]).

`inverse.qoi_covariance.qoi_posterior_covariance` already computes the exact
goal covariance, but in prior-whitened coordinates (CG on `I + K'K`), which needs
a prior factor `P` and reports no error bound beyond the CG stopping rule. The
operator of the parameter-space Hessian, a prior given only through a
precision, and an a posteriori error bound from the true residual were not
present, so a small module was added.

`inverse/gauss_newton.py` is not touched and not used. It is a nonlinear
least-squares solver (fixed-`lambda` Gauss-Newton with a line search and an
iteratively regularized variant with Morozov stopping) that returns an
estimate. The new module builds the Hessian operator at a given linearization
and answers one linear question of its inverse; it contains no iteration on the
parameters and no line search. A caller who linearizes at the iterate returned
by `gauss_newton_krylov` passes that Jacobian to `GaussNewtonOperator`.

## Decision

New module `inverse/goal_posterior.py` (experimental in `MODULE_STABILITY`,
exported from `probstat.inverse`), equation records EQ-INV-GOAL-001 to
EQ-INV-GOAL-003.

1. **`GaussNewtonOperator`** (EQ-INV-GOAL-001, classical, not read for this
   entry). `H v = J'(Gamma^-1 (J v)) + C0^-1 v`, built from a `LinearOperator`
   `J`, a noise covariance with `solve`, and a prior either as a covariance
   with `solve` or as a precision operator. It is an `OperatorBase`, so inputs
   and outputs are validated, and symmetric (`rmatvec = matvec`). `J` sits
   behind a counting wrapper: `jacobian_counts` (forward and transpose products
   separately) and `applications` (applications of `H`) are reported.
   `H` is positive definite when the prior is: `J' Gamma^-1 J` is positive
   semidefinite and `C0^-1` is positive definite. `forward_model` is
   `"linearized"` (default) or `"linear"`; the property `label` is
   `gauss_newton_laplace_approximation` or `exact_linear_gaussian`. The default
   is the safe label: exactness is a statement by the caller about the
   forward map, never inferred.
2. **`goal_posterior_covariance`**, three routes:
   - `"cg"` (default) and `"minres"`: one Krylov solve `H x = c`, variance `c'x`.
     The residual `r = c - H x` is recomputed from the returned iterate (one
     more product with `H`) and reported as `relative_residual`.
   - **Error bound** (EQ-INV-GOAL-002, derived here). With `e = H^-1 r`,
     `c'H^-1 c - c'x = c'H^-1 (c - H x) = c'H^-1 r`, and `||H^-1 c|| <= ||c||/ell`
     for any `ell <= lambda_min(H)`; Cauchy-Schwarz gives
     `|c'H^-1 c - c'x| <= ||r|| ||c|| / ell`. A lower bound exists for a diagonal
     prior, `ell = 1/max_i C0_ii`, because `J' Gamma^-1 J` is positive
     semidefinite; otherwise the caller supplies one. Without `ell` the field
     is `nan` with basis `"unavailable"`: a small residual alone does not bound
     the error of `c'x` for an ill-conditioned `H`. The bound is valid in exact
     arithmetic of the residual evaluation; rounding of that evaluation is not
     bounded and is not claimed. For CG from `x_0 = 0` there is a sharper
     identity (`c'H^-1 c - c'x_k = r_k'H^-1 r_k >= 0` in exact arithmetic,
     since `x_k'r_k = 0`); it is not used for the reported bound because
     MINRES does not have it.
   - `"low_rank"` (EQ-INV-GOAL-003): the goal case of EQ-INV-LG-007 and
     EQ-INV-LG-011, computed by calling `low_rank_posterior(method="lanczos")`
     with zero data (the covariance does not depend on the data) and
     `qoi_low_rank_covariance`. The module adds the accounting of products with
     `J` and `J'` through the counting wrapper and the `status`. The truncation
     bound `lambda_r/(1+lambda_r) ||(I - V_r V_r')P'c||^2` is reported with basis
     `"truncation_exact_pairs_assumed"`: it needs the retained pairs to be the
     exact leading eigenpairs, which small eigenpair residuals do not establish
     (the same statement as in `qoi_covariance`). It is therefore never marked
     certified.
3. **Statuses.** `status` is the specification status of the Krylov run
   (`converged`, `max_iterations`, `breakdown` for non-positive curvature,
   `singular`, ...), `nonfinite` for a non-finite variance, and for the
   low-rank route `converged` only if the largest eigenpair residual is at most
   `tolerance * max(lambda_1, 1)` and `max_iterations` otherwise (the Lanczos
   budget did not resolve the pairs). `converged` is `status == "converged"`;
   nothing unknown maps to success.
4. **Nonlinear problems.** For a nonlinear `G` the value is the Gauss-Newton
   Laplace approximation at the linearization point. It is exact for a linear
   `G` and Gaussian prior and can be far from the true posterior variance
   otherwise; the label states which.

## Fixture derivations

- **MI-41.** The specification gives `G = I`, `C0 = diag(4, 9)`, `Gamma = I`,
  `H = diag(1.25, 10/9)`, `Sigma = diag(0.8, 0.9)`, goal `c = (1, 2)`,
  variance `4.4`. Checked: `H = diag(1/4 + 1, 1/9 + 1) = diag(5/4, 10/9)`;
  `c'H^-1 c = 1 * 4/5 + 4 * 9/10 = 22/5 = 4.4`. The specification is correct.
  Prior-whitened eigenvalues `diag(4, 9)`, so the information gain is
  `(ln 5 + ln 10)/2 = (ln 50)/2`; the low-rank route with rank 2 reports
  `lambda_rank = 4`.
- **Dense problem** (4 x 3, `J = [[2,-1,0],[1,3,1],[0,1,-2],[1,0,1]]`,
  `Gamma = diag(1, 2, 1/2, 4)`, `C0 = [[4,1,0],[1,3,1],[0,1,2]]`,
  `c = (1, -2, 1/2)`): all entries are exact binary floats; the expected value
  `c'H^-1 c` comes from an exact `Fraction` inverse of
  `J' Gamma^-1 J + C0^-1`. `ell = 1/9 = 1/trace(C0)` is a valid lower bound
  (`lambda_max(C0) <= trace(C0)` for a positive definite `C0`).
- **Known spectrum.** `n = 10`, `J = diag(d) Q`, `d = (10, 5, 3, 2, 1, 1/2, 1/4,
  0, 0, 0)`, `Q = I - u u'/2` with `u = (1,1,1,1,0,...)` (`u'u = 4`, so `Q` is
  orthogonal and has dyadic entries), `Gamma = I`, `C0 = I`. Then
  `K'K = Q'diag(d^2)Q` has eigenvalues `100, 25, 9, 4, 1, 1/4, 1/16, 0, 0, 0`
  with eigenvectors the rows of `Q`. For `c = (1, -1, 2, 1/2, -1/2, 1, 0, 3/2,
  -2, 1)` and rank 4 the exact values (a `Fraction` script on the closed forms,
  independent of the module) are: prior variance `59/4`; exact variance
  `179389/21008 = 8.5390803...`; low-rank variance `931083/105040 =
  8.8640803...`; excess `0.325`; bound `tau ||(I - V V')c||^2` with `tau = 4/5`
  and `||(I - VV')c||^2 = 17/2`, i.e. `6.8`. The bound holds and is loose by a
  factor of about 21 because the omitted eigenvalues (at most 1) are far below
  the smallest retained one (4); this is reported, not hidden.
- **Nonlinear label.** `G(m) = m^2`, observation `y = 1`, noise variance 1,
  prior variance 4; at `m = 1`, `J = 2`, `H = 4/1 + 1/4 = 17/4`, Gauss-Newton
  variance `4/17 = 0.2353`. A trapezoidal quadrature of the density
  `exp(-(1 - m^2)^2/2 - m^2/8)` (bimodal at `m = +-1`) on `[-8, 8]` with 40001
  points gives variance `0.8223`, more than three times larger. The test
  asserts this gap so that the label is not decoration.
- **Large run.** `n = 10^4`, `J` the `(n-1) x n` first difference (a callback
  operator), `Gamma = I`, `C0 = I`: `H = D'D + I` is tridiagonal with diagonal
  `3` (`2` at both ends) and off-diagonal `-1`. The expected value comes from a
  Thomas solve written in the test. The run completes in 23 applications of
  `H` (20 CG iterations, relative residual 9.5e-11); `materialize` is never called (a guard records and
  would refuse any call), and under `tracemalloc` (n = 2000 in the fast tier,
  n = 10^4 in the slow tier) the peak is below 1/20 of one dense `n x n` float
  array.

## Consequences

- MI-41 passes; the matrix-free result agrees with the closed form within the
  reported bound.
- For a non-diagonal prior no error bound is available unless the caller gives
  `ell`; the result says so (`nan`, `"unavailable"`) instead of reporting the
  residual as an error.
- The low-rank bound is a truncation statement for exact leading eigenpairs,
  not a certificate.
- A prior with `solve` only (no factor) is supported by the CG/MINRES routes
  but not by the low-rank route, which needs a factor.
- No SciPy comparison was made; none is needed for these oracles.

## Verification evidence

Commands run at the repository root (base b19a6e28) with `PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_goal_posterior.py -q`: 26 passed, 1 skipped (the
  slow-tier test, skipped unless `PROBSTAT_SLOW=1`; with it set the n = 10^4
  memory test passes).
- `python -m unittest tests.test_goal_posterior` under Python 3.11.15 and
  3.13.14: 27 tests, OK (skipped=1) in both.
- Deliberately wrong variants (kept out of the commit), each failing at least
  one test: prior term dropped (8 failures); noise covariance applied instead
  of solved (3); `c'x` replaced by `x'x` (5); the data term doubled (7);
  `converged` forced to true (2). One variant survived the first version of the
  tests (error bound multiplied by `ell` instead of divided): a test of the bound
  formula from an exact `Fraction` residual was added and kills it.
- `python -m ruff check` and `python -m ruff format --check` on the new module,
  the new test file and the edited `__init__.py` and `stability.py`: clean;
  `python -m mypy --strict src/probstat/inverse/goal_posterior.py`: no issues.
- `python -m pytest tests/test_documentation_contract.py tests/test_architecture.py
  tests/test_stability.py tests/test_api_reference.py tests/test_math_reference.py
  tests/test_oracle_registry.py -q`: 83 passed (7811 subtests).
