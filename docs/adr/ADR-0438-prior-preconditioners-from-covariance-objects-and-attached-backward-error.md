# ADR-0438: Prior preconditioners from covariance objects, and backward error attached to Krylov results

- Status: Accepted (one new experimental module; no existing function changes)
- Date: 2026-12-05

## Context

The Hessian of a linear-Gaussian or Gauss-Newton inverse problem is
`H = J' R^-1 J + C^-1` (`GaussNewtonOperator`, ADR-0424). Its conjugate-gradient
solves were run unpreconditioned; the covariance objects of
`numerics.linalg.covariance_operators` and `numerics.linalg.covariance_like` were used only for
whitening and solves, not as preconditioners. Prior-whitened
formulations already exist in `inverse`: `inverse/qoi_covariance.py` runs CG on
`I + K'K` in prior-whitened coordinates (EQ-INV-LG-003, `K = W A P`),
`inverse/function_space_matrix_free.py` builds a "prior-preconditioned Hessian"
operator (EQ-INV-LIS-014), and `inverse/goal_posterior.py` describes both. They
are tied to those modules' own operators; `numerics.linalg` cannot import `inverse`
(layer rule), and no `numerics.linalg` function turned a covariance object into a
preconditioner for an arbitrary SPD Hessian, nor reported the original-system
residual of a split solve. `numerics.linalg.normwise_backward_error` exists
(`BackwardErrorEstimate`), but the Krylov solvers do not report it, and their
result classes are frozen, so a field cannot be added without editing them.

## Decision

1. **Module.** `uncertis.numerics.linalg.covariance_preconditioner` (experimental,
   exported from `uncertis.numerics.linalg`). It reads the covariance classes and the
   Krylov functions and edits neither.
2. **Identity** (EQ-LINALG-COVPRE-001; the whitened posterior precision of
   EQ-INV-LG-003 and EQ-INV-LIS-014, here for an arbitrary factor `L`). For `C = L L'` (any
   factor, not necessarily symmetric), `L' C^-1 L = I`, hence
   `L' H L = I + L' J' R^-1 J L`. `H x = b` is equivalent to
   `(L' H L) y = L' b`, `x = L y`; `L' H L` is symmetric positive definite
   when `H` is. `L' H L = L^-1 (C H) L`, so its eigenvalues are those of `C H`.
   With `M = R^-1/2 J L`, `L' H L = I + M'M`, whose eigenvalues are `1` and
   `1 + sigma_i^2` over the nonzero singular values of `M`.
3. **Forms.** `prior_preconditioner(C)` is the operator `P = C` for the
   `preconditioner` argument of `conjugate_gradient` (left form: `C v` only).
   `split_prior_preconditioning(H, C)` is `L' H L` with `transform_rhs`,
   `recover` and `transform_initial`; `H` is applied once per application and
   counted apart from the factor products. `prior_preconditioned_misfit(J, R, C)`
   builds `I + L' J' R^-1 J L` from the Jacobian, the noise solve and the
   factor, without `C^-1`. A library covariance factor is its own `L`
   (`unwhiten`, `unwhiten_transpose`, `whiten`); a positive definite
   covariance-like object is densified and factored by Cholesky
   (`factor_source = "dense_cholesky"`, `O(n^2)` storage, `O(n^3)` work).
4. **Refusals.** A `CovarianceFactorView` is used through its wrapped factor
   (no densification). A prior that is only positive semidefinite is refused with
   `ValueError` in every form (no `C^-1`, no Cholesky factor with a positive
   diagonal); no jitter. A prior that is not a covariance object gives
   `TypeError`; shapes are checked.
5. **Step bound** (derived here). `K = M'M` has rank at most `min(m, n)`, so
   `I + K` has at most `min(min(m, n) + 1, n)` distinct eigenvalues and conjugate
   gradients ends in at most that many steps in exact arithmetic (classical
   termination property, not read). It is exposed as
   `PriorPreconditionedMisfit.max_distinct_eigenvalues`. The tests rest on
   two discriminating fixtures: exact `Fraction` CG with `n = 5`, `rank(J) = 2`
   ends in exactly 3 steps (the unpreconditioned Hessian needs more), and with
   `n = 40`, `rank(J) = 4` both forms end in about `rank + 1` steps against
   many more for plain CG (a wrong left preconditioner, `P = I` or `P = C^-1`,
   fails). In floating point the tests allow a margin of steps.
6. **Solve helper.** `solve_prior_preconditioned(H, b, C, form=...)` runs CG in
   either form and returns the solution `x` of the ORIGINAL system, the CG
   result of the iterated system, the backward error and relative residual of
   `x` on `H x = b`, and the `H` products. The status is the CG status, never
   upgraded: the split form stops on `L'(b - H x)`, so the original residual is
   reported beside it (optional `original_tolerance` sets
   `original_residual_ok`).
7. **Attached backward error** (EQ-LINALG-COVPRE-002). `attach_backward_error(A,
   b, result, solution=None, operator_norm=None)` returns the unchanged result
   with `normwise_backward_error` of `result.solution` (or the given one) and
   `recursive_residual_gap`, the relative distance of the solver's residual
   figure from the recomputed one (`None` when `solution=` is given, since the
   solver's residual then belongs to another system) and `least_squares_caveat`
   (true for `cgls`, `lsqr`, `lsmr`, damped runs and non-square operators, where
   `eta` is the backward error of `Ax = b` as a consistent system and not a
   least-squares backward error). `accepts(tol)` requires status `converged`
   AND finite `eta <= tol`. With an estimated `||A||_2` (a lower bound) `eta`
   leans high and is not a certified bound.
8. **References.** Prior-preconditioned Hessians are recalled from the
   literature (`REF-BUI-THANH-ETAL-2013`, existing key) and not read in this
   work; no key was added.

## Consequences

- Prior preconditioning needs `C` applied or factored, never `C^-1`; for
  `GaussNewtonOperator` the data term remains the only place where `J` enters.
- Fixture on `n = 30`, `rank(J) = 3` (diagonal prior, standard deviations
  `1.0 + 0.1 i`, noise standard deviations `0.5, 1, 2`): CG at tolerance
  `1e-8` takes 4 steps on `I + L'J'R^-1 J L` and 32 on `H`.
- Not covered: nonsymmetric preconditioning (GMRES), a prior given only as a
  precision operator (`prior_precision`; no factor exists), low-rank updates
  of `C`, and any claim of conditioning bounds for the nonlinear case.

## Verification evidence

Commands run at the repository root (base 9c55d815), `PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_covariance_preconditioner.py`: 26 passed
  (Python 3.12). The module under Python 3.11 is reported in the package notes.
- Oracles in the tests (none imports the module): exact `Fraction` matrices
  `I + L'J'R^-1 J L` and `H = J'R^-1 J + C^-1` with a nonsymmetric `L`, an
  exact Fraction conjugate-gradient loop (termination in at most
  `rank(J) + 1 = 3` steps with a zero residual), a Fraction Gauss-Jordan
  inverse for the exact solve, the closed form `(5 + sqrt 5) / 2` of the
  spectral norm of `[[2, 1], [1, 3]]` for the backward error.
- Negative controls (kept out of the commit): a wrong transpose in the split
  operator (5 tests fail), `whiten` instead of `unwhiten` in the misfit
  operator (2 fail), a transposed `recover` (4 fail), `attach_backward_error`
  ignoring `solution` (2 fail), `accepts` ignoring the status (1 fails).
- Review fixes: `original_tolerance` is validated before the solve, the noise
  refusal names `R`, and the discriminating tests above kill the mutants
  `P = I`, `P = C^-1` (left form), a perturbed dense Cholesky factor, a bound
  that ignores the rank, and a wrongly normalized gap.
- `tests/test_documentation_contract.py`, `tests/test_architecture.py`,
  `tests/test_stability.py`, `tests/test_api_reference.py`,
  `tests/test_math_reference.py`, `tests/test_oracle_registry.py`; `ruff check`
  and `ruff format --check` on the new files; `mypy --strict` on the module.
