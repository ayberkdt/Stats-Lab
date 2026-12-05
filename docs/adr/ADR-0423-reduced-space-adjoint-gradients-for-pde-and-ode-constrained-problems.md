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
`numerics.linalg.assemble_bar_stiffness` (stiffness of the MI-39 test model) and the
operator convention `shape`, `matvec`, `rmatvec` of `numerics.linalg.LinearOperator`.
`inverse.forward.heat` was read: its operators are linear maps with an exact
transpose and need no adapter beyond `misfit_objective` plus
`affine_residual_model`; no wrapper was added for them.
`numerics.ImplicitCertificate` was not reused: its `primal_residual` is
defined through `F_u^-1 F` (one more solve) and its API takes dense matrices;
the result here carries the two residuals it actually recomputes.

## Decision

New module `inverse/reduced_functional.py` (experimental in `MODULE_STABILITY`,
names exported from `uncertis.inverse`).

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
   route), optional `solve_state`, `initial_state` and `residual_scale`.
   `affine_residual_model` builds `A u - B m - c` from dense rows or
   operators; its dense LU uses plain arithmetic and a pivot floor relative to
   the pivot row, so `Fraction` inputs give exact states and `diag(1, 1e-15)`
   is solved. Its `residual_scale` is `| |A||u| + |B||m| + |c| |_inf`, exact
   for dense rows and for an operator given with its entrywise `|A|`
   (`absolute_a`), and `|A u| + |B m| + |c|` for an operator without it.
   `misfit_objective` builds `1/2 (Cu - y)' W (Cu - y) + (s/2)(m - m0)' P
   (m - m0)` with its partial gradients (the direct dependence on `m`).
3. **`ReducedFunctional`** (EQ-INV-REDUCED-002). The state comes from the
   model's solver or a damped Newton iteration; the residual of whatever was
   returned is recomputed and accepted if `|R|_inf <= tol S`, with `S` the
   model's `residual_scale(u, m)` (a normwise backward-error scale: a
   backward-stable solve leaves `eps |R_u||u|`, which grows like `n^2` for a
   second-difference matrix and made the relative test refuse exact solves at
   `n = 2047`) or, without one, `S = |R(u_0, m)|_inf` at the fixed start. A
   start residual that is not finite gives `nonfinite` (it used to make the
   test vacuous). The Newton iteration starts from the integer zero and
   halves its step by division by `2^k`, so `Fraction` data stay exact.
   Statuses: `converged`, `max_iterations`,
   `stagnation`, `nonfinite`, `singular`; a user `StateSolveResult` whose status
   is not `converged` stays that status. `value` and `gradient` raise
   `StateSolveError` (carrying the result) for an unconverged state; the
   gradient record has `status` `singular`, `nonfinite` or `stagnation` when
   the adjoint solve fails or its scaled residual exceeds the tolerance.
   Counts: state solves, Newton linear solves, adjoint solves, tangent
   solves, residual and goal evaluations, cache hits and misses. The cache has
   one entry keyed on the type and value of each parameter (floats by
   `float.hex`, so `0.0` and `-0.0` differ, as do `0.5` and `Fraction(1, 2)`)
   and `model_version`; a repeated `gradient` returns the stored record with
   `cache_hit = True` and the current counts. `directional_derivative` is
   the tangent route and returns a `DirectionalDerivative` record: it solves
   `R_u du = -R_m dm`, verifies the solve by `|R_u du + R_m dm|` and flags a
   residual above the adjoint tolerance. It shares the solver and the
   hand-coded `R_m` products with the gradient, so it is a consistency check
   of the transposed against the plain callbacks, not an independent
   derivative.
4. **Adapters.** `ForwardMapFunctional(model, data, noise, regularization,
   reference)` over any forward model with `value`/`vjp`;
   `Rk4ReducedFunctional` over `rk4_adjoint_gradient` (the gradient of the
   discrete objective of the fixed RK4 map; `y0` and its sensitivity may be
   callables of the parameters; one `value` call runs both sweeps and says so
   in the counts).
5. **`taylor_test`** (EQ-INV-REDUCED-003): steps `h_0 2^-j`, remainders
   `R0`, `R1`, rounding floors, slopes, the longest run of slopes within a
   tolerance of two (reported as the window with its mean slope) and an
   `outcome`: `exact` (every `R1` at or below its floor while every `R0` is
   above it), `slope_two`, `unresolved` (every `R1` below its floor but the
   change of `J` not resolved, so a wrong gradient would look the same),
   `failed`, or `refused` (the gradient record is not converged). Only
   `exact` and `slope_two` pass.

Fixture values come from `tests/math_infra_oracles.py` (`mi_37` to `mi_40`),
which imports nothing from `uncertis`. The discrete MI-37 oracle is derived in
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
- A solve callback signals a singular `R_u` by raising `SingularStateError`
  or another `ArithmeticError` (`ZeroDivisionError`); that is read as
  `singular`. A `ValueError` or `TypeError` from a callback is a programming
  or input error and propagates (it was read as `singular` in the first
  version); so does the nonpositive-area error of the bar assembly.
- `Rk4ReducedFunctional` copies the initial state, observations, weights and
  a constant initial sensitivity at construction; `ForwardMapFunctional`
  calls `inverse.adjoint_gradient` for the misfit and its gradient and adds
  the quadratic term.
- `misfit_objective` validates the prior (finite entries, positive weights,
  finite non-negative scale) and `ReducedFunctional` checks its length
  against the model. The least-squares goal is the definition used; no
  literature key is cited for it.
- `Rk4ReducedFunctional` differentiates the fixed step schedule only; no
  adaptive steps, events or resets.
- The posterior goal covariance of MI-38 is checked here by building the
  reduced Hessian from gradient differences (exact in `Fraction`); a
  matrix-free Gauss-Newton operator is not part of this record.

## Verification evidence

Commands run at the repository root (base b19a6e28):

- `python -m pytest tests/test_reduced_functional.py -q -p no:cacheprovider`:
  72 passed (45 of the first version, with the changes of the review fixes,
  and 27 new tests that fail on the first version).
- `python -m unittest tests.test_reduced_functional` under Python 3.11.15 and
  3.13.14: 72 tests, OK on both.
- Contract suites (documentation contract, architecture, stability, API
  reference, math reference, oracle registry) with the test file, Python
  3.12.1: 155 passed.
- MI-37 at `n = 4095`, `m = 1.5`, with `|A|` supplied: state accepted,
  maximum error against the discrete eigenfunction below 1e-11 and against
  `m sin(pi x)/pi^2` below 2e-8; without `|A|` the same system is
  `stagnation` (the documented limit of the `|A u|` scale). State error
  against `m sin(pi x)/pi^2` falls by a factor 16 per fourfold refinement
  (meshes 63, 255, 1023).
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
