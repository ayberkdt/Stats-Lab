# ADR-0439: Interior-point method on sparse and matrix-free linear algebra

- Status: Accepted (one new experimental module; no existing function changes)
- Date: 2026-12-05

## Context

`minimize_interior_point` (ADR-0421) is a dense reference method: Jacobians and
Hessians are dense tuples, the reduced KKT system is factored by the dense
symmetric indefinite factorization. The specification (document 06, "Sparse
path") asks for the same method on sparse Jacobians (CSR) and sparse or product
Hessians, the reduced system solved by the sparse LDL' of ADR-0427 with its
inertia, and a matrix-free route by the saddle-point MINRES of ADR-0386 with a
block preconditioner where the inertia is unknown (then only convex problems).
The sparse LDL' of ADR-0427 is a quasi-definite factorization in a static
ordering: it needs a positive definite primal block and a negative definite
dual block. The dense method's inertia test (`(n, m, 0)`, positive definite on
`null(Jc)` only) is therefore not available on this storage, and the design
below says what replaces it.

## Decision

1. **Module.** `uncertis.numerics.optimize.constrained.interior_point_sparse` (experimental,
   exported from `uncertis.numerics.optimize`): `SparseConstraintBlock`,
   `SparseNonlinearProblem`, `minimize_interior_point_sparse`,
   `SparseInteriorPointResult`, `StepSolveRecord`. The problem carries the same
   data as `NonlinearProblem` (same sign convention `L = f + lambda'c + nu'g`,
   `nu >= 0`, bounds as extra rows) with Jacobians returned as
   `CSRMatrix`/`CSCMatrix` (or, for the matrix-free route, any object with
   `matvec`, `rmatvec`, `shape`) and Hessians (objective, and the weighted
   block Hessians) as sparse matrices or operators; a linear block may omit its
   Hessian. A flag `convex` declares the problem convex; declaring it with a
   nonlinear equality block is refused at construction.
2. **Iteration.** That of ADR-0421 (EQ-OPT-NLP-002, EQ-OPT-NLP-003), as a
   copy of its loop (parity of the accepted steps is tested on MI-23, 24, 25, 29;
   the closing note on a scaled gradient below the tolerance is not included):
   slack form, fraction to the boundary, multiplier safeguard, l1 merit with
   Armijo test on the unclipped model, dual reset, rejection of trials with a
   nonfinite or out-of-domain evaluation, convergence decided only on the
   original KKT residual. The shared small helpers are imported from
   `interior_point` (read-only); the unit-scale KKT residual is recomputed from
   `rmatvec` products (a test compares it with `nlp_kkt_residual` on the dense
   twin). Constraint and variable scaling and the derivative check are not
   offered. The result extends `NLPResult` (same fields) with the route, the
   per-iteration `StepSolveRecord` (shifts, attempts, inertia, factor size,
   fill-in, flops, refinement steps, Krylov iterations, residual), counts and the
   active and weakly active rows; `diagnostics` and `certificate` are `None`
   (no rank/LICQ computation, no Farkas certificate: an infeasible problem ends
   in `stagnation`, `max_iterations` or `singular`, never in
   `infeasible_certified`).
3. **Sparse route** (EQ-OPT-IPSPARSE-001). The reduced matrix is assembled
   from the symmetrized Hessian parts (asymmetry above `1e-8` relative refuses
   with `invalid_structure`), the sparse product `Jg' Sigma Jg` accumulated row
   by row (cost `sum nnz_row^2`) and the bound rows as diagonal entries; only the
   upper triangle is stored and both triangles are emitted from the same float,
   so the matrix is exactly symmetric, as `sparse_ldl_quasidefinite` requires.
   It is factored with `check_blocks=True`: the primal block `H + delta I` and the
   dual block `gamma I` are certified positive definite by their own Cholesky
   factors, so the inertia `(n, m, 0)` of the regularized matrix `K` is proved, not
   inferred from pivot signs. It is the inertia of `K`, not of the Newton matrix
   `T` (`gamma = 0`), which has it only if `Jc` has full row rank (duplicated
   equality rows give `(2, 2, 0)` for `K` and `(2, 1, 1)` for `T`).
   Without equality rows `sparse_cholesky` is used (the matrix is the primal
   block and the Cholesky factor is the proof). Inertia correction: if the
   primal block is not certified, `delta` is raised by the rule of the dense
   method (`1e-4`, then x100, then x8; from `max(last/3, 1e-4)` afterwards, up
   to `1e20`) and every attempt, every shift and the iterations with a positive
   shift are recorded. Because a quasi-definite matrix needs `gamma > 0`, a
   static dual regularization (default `1e-10 max(1, max|Jc|)^2`) is present
   whenever there are equality rows; the step is refined (at most three steps,
   each accepted only if the maximum-norm residual decreases) against the system
   with `gamma = 0`, so the regularization does not bias the step, and the
   remaining relative residual is recorded. The last shift is remembered after every factorization that used one, as in
   the dense method. The ordering (reverse Cuthill-McKee
   by default) is computed once and its permutation reused. Consequence, stated:
   a problem positive definite only on `null(Jc)` is shifted until the whole
   primal block is positive definite, which can need a larger shift than the
   dense inertia test.
4. **Matrix-free route.** The reduced operator is
   `SaddlePointOperator(W + Jg' Sigma Jg + diag(Sigma_bounds), Jc)` with the
   sum and composition operators of `numerics.linalg.operators` (a diagonal is a vector:
   no `n x n` array), solved by `solve_saddle_point_minres` with a block
   diagonal split preconditioner: Jacobi on the primal block (every diagonal
   entry at or below `1e-8` of the largest is replaced by the largest, or by one
   if all vanish) and
   `diag(gamma I + Jc diag(H)^-1 Jc')` on the Schur block, from the entries when
   the matrices are sparse (identity-like otherwise). Inertia of an operator is
   unknown, so the route is defined for convex problems only: `convex=True` is
   required (otherwise status `unsupported`, no evaluation), and the curvature
   `dx' W dx` of every step is tested; a value below `-1e-8 ||dx|| ||W dx||`
   stops the run with `invalid_structure`. The declaration is not provable by the
   library; the runtime test catches a violation only along the steps taken. The
   Newton step is inexact: the residual is measured against `T` (`gamma =
   0`), at most three refinement steps (a MINRES solve of the residual, kept only
   if it decreases) follow, and the step is used only if the relative residual is
   within `linear_residual_tolerance` (default `1e-8`; the MINRES stop label alone
   is not trusted), otherwise the run stops with `stagnation` and the message
   gives the residual and the iteration count. A user `gamma > 0` is therefore
   removed on this route too.
5. **Registration.** `numerics.optimize.constrained.interior_point_sparse` is registered
   experimental; the five names are exported from `uncertis.numerics.optimize`; new
   equation record EQ-OPT-IPSPARSE-001.

Derivation of the regularized solve (EQ-OPT-IPSPARSE-001). With `T =
[H + delta I, Jc'; Jc, 0]` and `K = T - gamma diag(0, I)`, the iteration `z_{k+1} =
z_k + K^-1 (r - T z_k)` has the error operator `I - K^-1 T = -gamma K^-1 diag(0,
I)`, of the order `gamma / lambda_min(Jc (H + delta I)^-1 Jc')` on the dual part
when `Jc` has full row rank (an order-of-magnitude statement). For a rank
deficient `Jc` the iteration does not converge. The refinement keeps a step only
if the residual decreases, and a final relative residual above
`linear_residual_tolerance` (`1e-8`) is recorded as `converged=False` and stops
the run with `stagnation` on both routes (the duplicated inconsistent rows
`x0 + x1 = 1`, `x0 + x1 = 2` are the test case). With consistent duplicated rows
the residual lies in the range of `T` and refines to rounding.

## Consequences

- Reference scope: pure Python; the timings of the tests are not a speed claim.
  A dense row of `Jc` or `Jg` gives an arrowhead matrix and large fill; the
  tests use banded data. Convergence is first-order (KKT) only.
- The sparse route proves the inertia but pays for it: `check_blocks` adds two
  Cholesky factorizations per attempt when there are equality rows.
- The matrix-free route needs many Krylov iterations as `mu` falls (the
  matrices become ill conditioned). It is a convex-only route by design and
  its reach is small. Finding from the review: on isotonic regression
  (`min 1/2 |x - a|^2`, `x_i - x_{i+1} <= 0`, `n - 1` general two-entry rows) the
  first version stagnated already at `n = 40` (original relative residual
  `1.7e-8` against `1e-8`, MINRES stopping on its own estimate). The refinement
  against `T` fixes `n = 40` (12 accepted steps, 734 Krylov iterations, error
  `1.9e-7` against the pool-adjacent-violators solution); `n = 100` (3113
  iterations) and `n = 300` (11051) still end in `stagnation` at the late
  iterations (relative residual `2.7e-7` and `4.4e-8`). No preconditioner better
  than the diagonal one was tried; only bound-constrained quadratic programs and
  small general-row problems are claimed. The sparse route solves `n = 100` and
  `n = 300` of the same problem (error `2.2e-7`, `1.9e-7`).
- Out of scope: scaling, derivative check, infeasibility certificates, the
  second-order correction, a restoration phase, and passing a precomputed
  symbolic factorization on the LDL' path (`sparse_ldl_quasidefinite` does not
  take one; the permutation is reused). The Cholesky path (no equality rows)
  does reuse the symbolic factorization.

## Verification evidence

Commands run at the repository root (base 9c55d815) with
`PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_interior_point_sparse.py`: 31 tests passing.
  Fixtures: MI-23, MI-24, MI-25, MI-29 through both routes against the closed
  forms of `tests/math_infra_oracles.py` and against `minimize_interior_point`
  on the dense twins (solution, multipliers, KKT residual equal to
  `nlp_kkt_residual` within `1e-12`); accepted steps agree with the dense
  method (MI-23: 5, MI-24: 1, MI-25: 7, MI-29: 5, on the same starts); Krylov
  iterations of the matrix-free route: 5, 3, 14, 5. A bounded sparse QP with
  `n = 6` (with and without two pair equalities) against an exact enumeration of
  all `3^6` active sets in `Fraction`. A sparse QP with bounds at `n = 10^4`
  (tridiagonal `Q`, `0 <= x <= 0.05`, tolerance `1e-7`, 11 accepted steps, 9496
  active and 22 weakly active rows at the end), run under `no_dense_guard` (which
  only intercepts `materialize`: that no dense array is formed rests on the
  assembly, which uses one dictionary per row), with its KKT residual recomputed in the test from the
  returned point (no fill-in, factor of `2 n - 1` entries); a QP at `n = 2000`
  with 500 equalities (inertia `(2000, 500, 0)`, refined residual below
  `1e-10`); the matrix-free route at `n = 200` with 20 equalities. Concave
  `min -x^2` on `[-1, 2]`: 5 of 10 iterations needed a primal shift, the
  largest `13.65`, up to 6 attempts in one iteration (Cholesky path). The shift
  through the quasi-definite LDL' with an equality row: `min -x1^2 + x2^2 + x3^2`,
  `x1 + x2 + x3 = 1`, `x1 <= 2` gives `x = (2, -1/2, -1/2)`, `lambda = 1`, upper
  multiplier `3` (by hand) with proved inertia `(3, 1, 0)` of `K`. Isotonic
  regression against pool adjacent violators (plain Python), the exact multipliers
  `nu_i = -sum_{j<=i}(x_j - a_j)`; an unconstrained quadratic on both routes (the
  review found a division by zero there; fixed).
- Negative controls (kept out of the commit): the sign of the equality
  residual in the right-hand side flipped, the sign of the inequality
  multiplier term flipped in the KKT stationarity, and the transposed `Jc` block
  dropped from the assembly each fail at least one test of the module.
- `ruff check`, `ruff format --check` on the two files and `mypy --strict` on
  the module: clean.
