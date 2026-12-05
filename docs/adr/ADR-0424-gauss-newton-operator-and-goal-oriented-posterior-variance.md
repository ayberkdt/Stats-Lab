# ADR-0424: Gauss-Newton operator and goal-oriented posterior variance, matrix-free

- Status: Accepted (one new experimental module; no existing function changes)
- Date: 2026-12-04

## Context

Fixture MI-41 asks for the posterior variance of a linear goal `q = c'm` of a
Gaussian inverse problem from the Gauss-Newton Hessian
`H = J' Gamma^-1 J + C0^-1`, without a dense Jacobian, without a dense `n x n`
Hessian and without inverting a covariance. A search of `src/uncertis/numerics/linalg`
and `src/uncertis/inverse` found these pieces, which were reused and not
rewritten:

- `numerics.linalg.LinearOperator`, `OperatorBase`, `CountingOperator` (operator
  protocol and product counts), `numerics.linalg.conjugate_gradient` and
  `numerics.linalg.minres`, `numerics.linalg.lanczos_eigenpairs`;
- the covariance factors of `numerics.linalg.covariance_operators` (`DiagonalCovariance`,
  `DenseCovariance`, `BlockDiagonalCovariance`, `ScaledIdentityCovariance`) with
  their `solve`, `apply` and `factor_operator`;
- `inverse.low_rank_posterior` (Lanczos eigenpairs of the prior-preconditioned
  data-misfit Hessian `K'K`, [EQ-INV-LG-007]) and
  `inverse.qoi_low_rank_covariance` (low-rank goal covariance and its
  truncation bound, [EQ-INV-LG-011]).

`inverse.gaussian.qoi_covariance.qoi_posterior_covariance` already computes the exact
goal covariance, in prior-whitened coordinates (CG on `I + K'K`, whose
eigenvalues are at least one). It recomputes the true residual and states an
entry bound of `10 tol sqrt(C0_ii C0_jj)`, valid for every prior factor, and it
also returns cross covariances of several goals. What it does not offer is the
parameter-space Hessian as an operator, a prior given only through a precision
(it needs the factor `P`), and a bound quadratic in the residual; so a small
module was added for the single-goal case. A goal matrix `C H^-1 C'` is not
implemented here and is deferred to `qoi_posterior_covariance`.

The covariances are used through `solve`/`apply` (duck typing) and not through
`core.observation_protocols.CovarianceLike`, because its `to_dense`
would invite densification; the library covariance classes satisfy both.

`inverse/gauss_newton.py` is not touched and not used. It is a nonlinear
least-squares solver (fixed-`lambda` Gauss-Newton with a line search and an
iteratively regularized variant with Morozov stopping) that returns an
estimate. The new module builds the Hessian operator at a given linearization
and answers one linear question of its inverse; it contains no iteration on the
parameters and no line search. A caller who linearizes at the iterate returned
by `gauss_newton_krylov` passes that Jacobian to `GaussNewtonOperator`.

## Decision

New module `inverse/goal_posterior.py` (experimental in `MODULE_STABILITY`,
exported from `uncertis.inverse`), equation records EQ-INV-GOAL-001 to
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
   - **Interval** (EQ-INV-GOAL-002, derived here). For any `x`, with
     `r = c - H x` recomputed from the returned iterate (one more product with
     `H`), `c = H x + r` and the symmetry of `H` give the exact identity
     `c'H^-1 c = c'x + x'r + r'H^-1 r`. `H` is positive definite, so
     `r'H^-1 r >= 0`; since `J' Gamma^-1 J` is positive semidefinite,
     `H >= C0^-1`, i.e. `H^-1 <= C0` in the Loewner order, and with
     `ell <= lambda_min(H)`, `r'H^-1 r <= min(r'C0 r, ||r||^2/ell)`. The result
     reports `variance = c'x + x'r` (also `raw_estimate = c'x`) and the
     one-sided interval `[variance, variance + q]`, `q` the minimum of the
     available parts, as `error_bound`. `r'C0 r` needs only an application of
     the prior covariance, so a dense library prior has a bound; `ell` is
     automatic for a diagonal prior covariance (`1/max_i C0_ii`, divided by
     `1 + 2^-50` to absorb the rounding of the stored standard deviations) or
     a diagonal prior precision (smallest entry), or supplied by the caller.
     For CG from `x_0 = 0` in exact arithmetic `x'r = 0`; the identity holds
     for MINRES too, where `x'r` is generally nonzero and is added. The
     earlier first-order bound `||r|| ||c|| / ell` is replaced: it is linear in
     `||r||`, while this one is quadratic.
   - **Assumptions of the label.** The interval needs `Gamma` symmetric positive
     definite and `rmatvec` of the Jacobian to be the adjoint of `matvec`. The
     first is guaranteed only for the library covariance classes, so a foreign
     noise object (anything with `dimension` and `solve`) gets no bound unless
     the caller supplies `ell`, with its own basis `residual_caller_ell` (as
     good as the claim). The second is not checked by the bound; both Krylov
     routes run a symmetry probe of `H` (two products, counted) and raise
     `ValueError` for a visibly wrong transpose (CG did not before; MINRES
     always did). The basis labels are `residual_library_covariance`,
     `residual_caller_ell` and `unavailable`. The bounds hold in exact
     arithmetic of the final residual evaluation; its rounding is not bounded.
   - `"low_rank"` (EQ-INV-GOAL-003): the goal case of EQ-INV-LG-007 and
     EQ-INV-LG-011, computed by calling `low_rank_posterior(method="lanczos")`
     with zero data (the covariance does not depend on the data) and
     `qoi_low_rank_covariance`. The module adds the accounting of products with
     `J` and `J'`: `iterations` is the number of Lanczos steps performed (taken
     from the eigensolver's counts; fewer than requested when an invariant
     subspace is found), and the Jacobian counts are the steps plus one product
     with each of `J` and `J'` for the unused posterior mean of the zero data.
     `requested_rank` and `rank` are both reported and `rank_reduced` flags
     fewer retained pairs than requested (the remaining spectrum inside the
     Krylov space is then zero). The truncation bound
     `lambda_r/(1+lambda_r) ||(I - V_r V_r')P'c||^2` is reported with basis
     `"truncation_exact_pairs_assumed"`: it needs the retained pairs to be the
     exact leading eigenpairs, which small eigenpair residuals do not establish
     (the same statement as in `qoi_covariance`). It is therefore never marked
     certified. Arguments of the other route (`max_iterations`,
     `smallest_eigenvalue_lower_bound` here; `rank`, `oversampling` for the
     Krylov routes) raise `ValueError`.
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
  Thomas solve written in the test. The run completes in 25 applications of
  `H` (20 CG iterations, the symmetry probe and the residual check included; the
  interval width `r'C0 r` is about 4e-17, below the rounding of the reference
  solve, which the test allows for); `materialize` is never called (a guard records and
  would refuse any call), and under `tracemalloc` (n = 2000 in the fast tier,
  n = 10^4 in the slow tier) the peak is below 1/20 of one dense `n x n` float
  array.

## Consequences

- MI-41 passes; the matrix-free result agrees with the closed form within the
  reported bound.
- A library prior (dense included) has a bound from `r'C0 r` alone. A foreign
  noise object or a prior known only through a non-diagonal precision gets none
  unless the caller gives `ell`; the result says so (`nan`, `"unavailable"`)
  instead of reporting the residual as an error.
- The low-rank bound is a truncation statement for exact leading eigenpairs,
  not a certificate.
- A prior with `solve` only (no factor) is supported by the CG/MINRES routes
  but not by the low-rank route, which needs a factor.
- No SciPy comparison was made; none is needed for these oracles.
- The Krylov routes now cost two more products with `H` for the symmetry probe
  (counted in the result).

## Verification evidence

Commands run at the repository root (base b19a6e28) with `PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_goal_posterior.py -q`: 40 passed, 1 skipped (the
  slow-tier test, skipped unless `UNCERTIS_SLOW=1`; with it set the n = 10^4
  memory test passes).
- `python -m unittest tests.test_goal_posterior` under Python 3.11.15 and
  3.13.14: 41 tests, OK (skipped=1) in both.
- Deliberately wrong variants (kept out of the commit), each failing at least
  one test: prior term dropped (8 failures); noise covariance applied instead
  of solved (3); `c'x` replaced by `x'x` (5); the data term doubled (7);
  `converged` forced to true (2). One variant survived the first version of the
  tests (error bound multiplied by `ell` instead of divided): a test of the bound
  formula from an exact `Fraction` residual was added and kills it. After the
  interval of EQ-INV-GOAL-002 replaced that bound, further variants were tried
  against the new tests, each failing at least one: the automatic `ell` from the
  smallest instead of the largest prior variance; the low-rank status forced to
  `converged`; the term `x'r` dropped; the maximum instead of the minimum of the
  bound parts (2 failures); the CG symmetry probe removed; `iterations` taken
  from the request instead of the Lanczos steps; the `ell` margin removed (the
  variances 3, 6 and 1e-3 then exceed the exact `1/variance`).
- `python -m ruff check` and `python -m ruff format --check` on the new module,
  the new test file and the edited `__init__.py` and `stability.py`: clean;
  `python -m mypy --strict src/uncertis/inverse/gaussian/goal_oriented.py`: no issues.
- `python -m pytest tests/test_documentation_contract.py tests/test_architecture.py
  tests/test_stability.py tests/test_api_reference.py tests/test_math_reference.py
  tests/test_oracle_registry.py -q`: 83 passed (7811 subtests).
