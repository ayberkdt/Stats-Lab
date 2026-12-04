# ADR-0423: Reduced-space adjoint gradients for PDE- and ODE-constrained problems

- Status: Accepted (one new experimental module; no existing function changes)
- Date: 2026-12-04

## Context

Document 08 of the mathematical-infrastructure specification asks for
adapters (not a new protocol) that turn a state equation `R(u, m) = 0`, a goal
`Q(u, m)` and a pair of solves into a reduced functional `J(m) = Q(u(m), m)`
with its adjoint gradient, separate counts of state and adjoint solves, state
and adjoint residuals, a cache that is never reused for another `m`, and a
Taylor test with its window. The fixtures are MI-37 (1D Poisson control),
MI-38 (three-node thermal inverse problem), MI-39 (static bar) and MI-40
(`x' = -a x` with fixed-step RK4).

A search of `src` and `tests` for `ResidualModel`, `StateSolveResult`,
`ReducedFunctional` and `ReducedGradient` found no hit. The building blocks
that were reused are `inverse.TridiagonalFactorization` (factor once, solve
with `A` and `A'`; used for the Poisson fixture), `inverse.EllipticDiffusion1D`
(forward model with `value` and `vjp`, wrapped by `ForwardMapFunctional`),
`numerics.rk4_adjoint_gradient` (wrapped by `Rk4ReducedFunctional`),
`linalg.assemble_bar_stiffness` (stiffness of the MI-39 test model) and the
operator convention `shape`, `matvec`, `rmatvec` of `linalg.LinearOperator`.
`inverse.heat_models` was read: its operators are linear maps with an exact
transpose and need no adapter beyond `misfit_objective` plus
`affine_residual_model`; no wrapper was added for them.
`numerics.ImplicitCertificate` was not reused: its `primal_residual` is
defined through `F_u^-1 F` (one more solve) and its API takes dense matrices;
the result here carries the two residuals it actually recomputes.

## Decision

New module `inverse/reduced_functional.py` (experimental in `MODULE_STABILITY`,
names exported from `probstat.inverse`).

1. **Reduced gradient** (EQ-INV-REDUCED-001, derived here). Tangent
   `R_u du = -R_m dm`, adjoint `R_u' p = -Q_u`, gradient `Q_m + R_m' p`. With
   the convention of document 08 (`A' lambda = J_u`, `j_m = J_m - B' lambda`,
   `A = F_u`, `B = F_m`) the relation is `p = -lambda`. The adjoint is that of
   the discrete residual (boundary, quadrature, ordering included), not a
   discretization of a continuous adjoint; a mass-matrix gradient is
   `M^-1 g`, left to the caller.
2. **`ResidualModel`** bundles callbacks: residual, `state_solve(u, m, rhs,
   transpose)`, `state_product` (needed so the adjoint residual is computed
   from a product, not from the solver that produced the adjoint),
   `parameter_transpose_product`, optional `parameter_product` (tangent
   route), optional `solve_state` and `initial_state`. `affine_residual_model`
   builds `A u - B m - c` from dense rows or operators; its dense LU uses plain
   arithmetic, so `Fraction` inputs give exact states.
   `misfit_objective` builds `1/2 (Cu - y)' W (Cu - y) + (s/2)(m - m0)' P
   (m - m0)` with its partial gradients (the direct dependence on `m`).
3. **`ReducedFunctional`** (EQ-INV-REDUCED-002). The state comes from the
   model's solver or a damped Newton iteration; the residual of whatever was
   returned is recomputed and accepted if `|R|_inf <= tol |R(u_0, m)|_inf`
   (`u_0` the fixed start). Statuses: `converged`, `max_iterations`,
   `stagnation`, `nonfinite`, `singular`; a user `StateSolveResult` whose status
   is not `converged` stays that status. `value` and `gradient` raise
   `StateSolveError` (carrying the result) for an unconverged state; the
   gradient record has `status` `singular`, `nonfinite` or `stagnation` when
   the adjoint solve fails or its scaled residual exceeds the tolerance.
   Counts: state solves, Newton linear solves, adjoint solves, tangent
   solves, residual and goal evaluations, cache hits and misses. The cache has
   one entry keyed on the exact parameter vector and `model_version`.
   `directional_derivative` is the tangent route, an independent check of the
   adjoint.
4. **Adapters.** `ForwardMapFunctional(model, data, noise, regularization,
   reference)` over any forward model with `value`/`vjp`;
   `Rk4ReducedFunctional` over `rk4_adjoint_gradient` (the gradient of the
   discrete objective of the fixed RK4 map; `y0` and its sensitivity may be
   callables of the parameters; one `value` call runs both sweeps and says so
   in the counts).
5. **`taylor_test`** (EQ-INV-REDUCED-003): steps `h_0 2^-j`, remainders
   `R0`, `R1`, rounding floors, slopes, the longest run of slopes within a
   tolerance of two (reported as the window with its mean slope), an `exact`
   flag for a goal that is affine along the direction.

Fixture values come from `tests/math_infra_oracles.py` (`mi_37` to `mi_40`),
which imports nothing from `probstat`. The discrete MI-37 oracle is derived in
that module: `sin(pi x_i)` is an eigenvector of the stencil with eigenvalue
`4 sin^2(pi h/2)/h^2` and `h sum sin^2 = 1/2` on the grid, so
`J_h(m) = (m/lam_h - beta)^2/4 + alpha m^2/2`.

## Consequences

- Inexact state or adjoint solves change the gradient; both residuals are
  reported and judged against tolerances, and no bound on the gradient error
  is claimed.
- The cache cannot see a mesh or coefficient change behind the callbacks;
  `model_version` and `invalidate` are the documented remedy. A test shows
  the stale value is returned until the version changes.
- A callback that raises `ValueError` while solving is read as `singular`;
  an input error found by the residual callback itself (the bar with a
  nonpositive area) propagates as `ValueError`.
- `Rk4ReducedFunctional` differentiates the fixed step schedule only; no
  adaptive steps, events or resets.
- The posterior goal covariance of MI-38 is checked here by building the
  reduced Hessian from gradient differences (exact in `Fraction`); a
  matrix-free Gauss-Newton operator is not part of this record.

## Verification evidence

Commands run at the repository root (base b19a6e28):

- `python -m pytest tests/test_reduced_functional.py -q -p no:cacheprovider`:
  45 passed.
- `python -m unittest tests.test_reduced_functional` under Python 3.11.15:
  45 tests, OK.
- MI-37 error against the analytic problem at `m = 1.5`, meshes 31, 63, 127,
  255: objective errors 5.178e-05, 1.294e-05, 3.235e-06, 8.087e-07 (observed
  orders 2.0004, 2.0001, 2.00003); gradient errors 2.833e-05, 7.081e-06,
  1.770e-06, 4.425e-07 (orders 2.0003, 2.0001, 2.00002). Value and gradient
  agree with the discrete closed form to 1e-9 relative on every mesh.
- MI-37 Taylor test at `m = 0.7`, `n = 63`: window `(1.0, 0.001953125)`, ten
  points, mean slope 2.0000000001; a flipped gradient and a gradient scaled by
  1.05 both fail (slopes tend to one).
- MI-38 gradient, state, reduced Hessian and goal variance are equal as
  `Fraction` objects to the oracle values; the data-only reduced Hessian has
  determinant exactly 0 while every solve converged.
- MI-39 displacements, compliance and gradient agree with the hand formulas
  to 1e-11 relative; one element reproduces `F^2 L/(E A)` and
  `-F^2 L/(E A^2)`.
- MI-40 discrete gradient equals the exact map derivative (1e-12 relative) by
  both the residual-model route and the RK4 adapter; the gap to the
  continuous derivative falls with order 4 (observed between 3.5 and 4.5 over
  four halvings of the step).
- `ruff check`, `ruff format --check` and `mypy --strict` on the new module and
  `ruff` on the test file: clean.
