# ADR-0449: Regularized bilevel approximation and an operator route for the solution-derivative certificate

- Status: Accepted (additive: new experimental names in `uncertis.numerics.implicit.kkt`; no existing function changes)
- Date: 2026-12-05

## Context

ADR-0422 differentiates the solution map of a nonlinear program through the
dense KKT matrix `K = [[H, Jc', JA'], [Jc, 0, 0], [JA, 0, 0]]` and refuses when
the data are not a strict KKT point (weak activity: `nondifferentiable`; singular
`K`: `singular`). Two gaps remain (document 07, rows MR-07-07 and MR-07-04).

1. A bilevel objective at a degenerate inner solution has no derivative, yet a
   caller sometimes wants a direction anyway. That is a regularized
   approximation, and it must never be mistaken for the certified derivative.
2. The certificate needs a dense `K`, so it stops at a few thousand unknowns.
   The linear algebra layer has matrix-free operators and MINRES (ADR-0386,
   ADR-0427); the derivative can use them.

## Decision

1. **Regularized approximation** (EQ-IMPL-KKT-008, derived here).
   `regularized_kkt_solution_map(problem, point, regularization=alpha)` returns
   `dz_alpha = -(K'K + alpha I)^-1 K' R_theta d` and the adjoint
   `a = K (K'K + alpha I)^-1 Q_z`, which satisfies the dot identity exactly. If
   `K` is nonsingular, `dz_alpha - dz = alpha (K'K + alpha I)^-1 K^-1 r`, so the
   error is linear in `alpha` and bounded by `alpha |K^-1|_2^3 |r|_2`; that
   bound is not evaluated by the code (`|K^-1|` is not computed), and where the
   exact derivative does not exist nothing bounds the error. The result is a
   `RegularizedKKTMap` whose certificate (`RegularizedDerivativeCertificate`)
   carries `certified=False`, the regularization, the label
   `uncertified_regularized_approximation` and, where the exact derivative
   exists, the difference to it. `__post_init__` refuses `certified=True`. The
   common status vocabulary has no "uncertified" entry, so these objects carry
   `solve_status` and `certified`, not `status`.
2. **Solve without normal equations.** Both solves are least-squares problems
   on the stacked matrix `[K; sqrt(alpha) I]` solved by the existing
   `householder_qr`: the tangent minimizes `|K y + r|^2 + alpha |y|^2`, and the
   adjoint is `(K K' + alpha I)^-1 K q`, the minimizer for the stacked `K'`. The
   first version formed `K'K + alpha I` and used LU; the reviewer measured a
   relative error of 1e-3 against an exact Fraction Tikhonov solve at cond(K)
   1e7 and alpha 1e-16 (forward error grows like `eps cond(K)^2`). With QR the
   same case gives about 1e-10 (a test pins 1e-8).
3. **`BilevelObjective.approximate(theta, regularization=..., weak_rows=...)`**
   is opt-in and separate from `__call__`, which is unchanged. It returns an
   `ApproximateBilevelResult` with the value, the regularized gradient, the exact
   status and gradient (when the certified route succeeds), their difference, the
   regularization, the weak-row policy (`"active"` or `"inactive"`), the inner
   status and the count of inner solves. `certified` is always `False`.
4. **A record that is not a KKT point is refused.** The certified route runs
   its Newton-correction test (EQ-IMPL-KKT-007) only while its status is still
   `converged`, and its scaled stationarity test is absent when no constraint
   term is nonzero. A record refused as `singular` or `nondifferentiable`
   therefore had no closeness test at all, and the first version differentiated
   such records (reviewer cases: MI-33 at `x = 0, nu = 0, theta = 5`, and a
   singular-Hessian `f` at gradient `(0.5, 0.5)`). The regularized map now runs
   the regularized Newton correction `(K'K + alpha I)^-1 K' R` (by the same
   stacked QR) of the residual `R = (grad_x L, c, g_A)` of the record whenever
   the certified route stopped before its own test, and refuses with
   `unsupported` if the primal part exceeds `kkt_tolerance` times the size of
   `x` or the multiplier part exceeds `kkt_tolerance` times the size of the
   multipliers, where for each constraint row the multiplier size is the
   larger of its multiplier and `max_i (|grad_i| + (|H||x|)_i + (|J'||mult|)_i)
   / |J_row|_inf` over the coordinates the row touches (multiplier units and
   local to the support: a rounding-level residual at a weakly active row with
   all multipliers zero was refused by the first version, and a global
   `|H|_inf |x|_inf` let a huge Hessian entry in an untouched coordinate hide a
   real residual, S = 1e8 and 1e10 cases), floored by `solution_floor`. Genuine degenerate solutions
   (the weakly active kink, a point of the solution set of the singular
   problem) pass.
5. **Silently wrong results are documented where a caller reads them.** On the
   quartic MI-34 (`R_theta d = 0` at the solution) the approximation returns 0
   against the true derivative 1, with `solve_status="converged"`; this is in
   the docstrings of `approximate`, `regularized_kkt_solution_map` and
   `RegularizedKKTMap`.
6. **Operator route** (EQ-IMPL-KKT-009). `operator_kkt_solution_map(problem,
   point, ...)` takes an `OperatorKKTProblem` (callbacks returning sparse
   matrices or operators; `operator_problem_from_dense` adapts a dense
   `KKTProblem`). `K` is a matrix-free symmetric operator built from
   `VStackOperator`, `SelectionOperator` and `ComposedOperator`; tangent and
   adjoint come from MINRES (`uncertis.numerics.linalg.minres`). No dense `K` is formed.
   The tests forbid the dense entry points of the module (`_block_kkt`, dense
   LU and QR, the stacked ridge builder) while the operator route runs, and
   also run under `no_dense_guard`, which sees only calls of `materialize`.
7. **Residual acceptance** is a backward-error test, block by block: each block
   residual (`H x + Jc' lambda + JA' nu`, `Jc x`, `JA x`, from the unsolved
   blocks, a code path different from the stacked operator) is divided by its
   own scale (the norms of its terms and right-hand side, plus `|J|_inf |x|_inf`
   for a constraint block: `|J|_inf |x|_inf` from the row norms when they can be
   read, else a power-iteration lower bound of `|J|_2` from products times
   `|x|_2` (up to `sqrt(n)` more lenient than the infinity-norm form, still a
   valid backward-error scale; a start vector with a zero product is replaced
   by a fresh one); with no scale at all a rounding-level residual divided by a
   rounding-level scale refused every constrained problem with an opaque
   Jacobian in the first review fix), and the largest quotient must be at most
   the tolerance. The first version divided by the
   largest block scale, so a 2e-6 constraint error under a 1e6 stationarity
   term was accepted; the test now refuses it. The limit of the method: an
   absolute error that is small against `|J| |x|` passes (reviewer case,
   solution entries 5e5 and an error of 0.008 in `d(x1 + x2)`, accepted also at
   the default tolerance 1e-8); it is the tolerance that admits it, since a
   rounding-level solve would be off by about 2e-10. A test pins it as a
   documented limit.
8. **What the operator certificate says.** `OperatorDerivativeCertificate`
   extends `SolutionDerivativeCertificate` but its docstring overrides the
   meaning of `status`: `"converged"` means that the record passed its tests and
   the solves passed their residual test, not that nonsingularity or second
   order was shown. A new field `nonsingularity` is `"not established"` or
   `"witness of singularity"` (constants `OPERATOR_NOT_ESTABLISHED`,
   `OPERATOR_SINGULAR_WITNESS`); no value means "established".
   `rank_upper_bound` is `N - 1` with a witness and `None` without one (the
   first version reported `N`, which read as full rank), and
   `probe_steps_run` records the depth. No inertia without a factorization, so
   `second_order_sufficient=None`.
9. **Probe.** A Lanczos probe on `K^2` (the null eigenvalue sits at the edge of
   the spectrum) gives `sigma_max_lower` and `sigma_min_upper` from the largest
   and smallest Ritz vectors, each by one fresh product with `K`. Because
   `|Kv|/|v| <= |K|_2` and `|Ku|/|u| >= sigma_min` hold for any vectors, the
   ratio is a lower bound of `cond_2` in exact arithmetic and a witness
   (`sigma_min_upper <= singular_tolerance * sigma_max_lower`) proves numerical
   singularity. The probe now calls `uncertis.numerics.linalg.lanczos_eigenpairs` on
   `ComposedOperator([K, K])` (the first version had its own recurrence). That
   routine returns every Ritz vector with full reorthogonalization, which costs
   `O(k^2 n)`; it gives what the probe needs and the cost is accepted (the
   n=10^4 agreement test went from about 12 to 18 s in the review run). No
   tridiagonal eigensolver was added: `lanczos_eigenpairs` and the probe both
   rely on `symmetric_eigen`.
10. **Probe depth is a measured limit, and it does not follow the order.** On a
    duplicated active bound row, with the new probe, `sigma_min_upper` was 0.066
    after 30 steps, 3e-5 after 60 and 6e-11 after 100 at order 332 (witness at
    100). The reviewer measured, with the first probe, 200 steps finding it at
    orders 332 and 1102 and 250 steps at order 3302: the depth levels off near
    200 to 250 for this family, as expected from the gap ratio above the null value
    of `K^2`, not from the order. The default 30 steps misses it at order 332
    and a miss at order 10^4 is expected but was not measured (cost). The tests
    pin the miss at the default depth (status `converged`, `nonsingularity ==
    "not established"`), the witness at 100 steps, a witness at 20 steps on a
    system of order 1002 whose `K^2` has four distinct eigenvalues, and the
    exact regime (steps capped at the order 68). `max_condition` refuses when
    the lower bound exceeds it; no default is set (a condition lower bound of
    1.8e7 with no witness was observed on the singular case).
11. **Rejected: a truncated MINRES inverse-iteration probe.** On a singular `K`
    it appeared to find a null vector at 100 iterations and lost it at 300
    (MINRES converges to the least-squares solution, which ignores the null
    space). It was replaced by the Lanczos probe above.

## Consequences

- The certified route is unchanged; `BilevelObjective.__call__` is unchanged.
- A regularized derivative can be wrong. On MI-34 the approximation returns 0
  with `solve_status="converged"`, and where the exact derivative does not
  exist nothing in the result says how large the error is.
- The operator route cannot prove nonsingularity or sufficiency of second
  order; it refuses when it finds evidence, and when a solve or the residual
  test fails. With an exactly singular `K` that the probe misses, the tangent
  is the minimum-norm solution of a consistent system and the multiplier
  derivatives of dependent rows are one member of a family (`dx` is right, the
  sum over the copies is right, each copy is arbitrary).
- New names are exported from `uncertis.numerics` (experimental).

## Open findings

- **O1: the row-local multiplier limit is an unweighted maximum.** The record test
  of the regularized map limits the multiplier correction of a constraint row by
  `tol` times the largest coordinate size over the support of the row. Any nonzero
  entry counts, however small. A weakly active row that touches a stiff coordinate
  therefore inherits that coordinate's size. Example: `H = diag(1, 1e8)`, the row
  `g = -x1 - eps (x2 - 1)`, record `x = (0, 1)`, `nu = 0`, gradient `-0.5` in the
  first coordinate. The record is not a KKT point (the solution is interior), the
  certified route returns `nondifferentiable`, and the regularized map is
  `converged` with the `"active"` policy and ridge `1e-12`, for `eps` from `1e-300`
  to `1e-3` (the second coordinate has size `1e8`, so the limit becomes about 1 and
  the correction 0.5 passes). Ridge `1e-6` and the `"inactive"` policy refuse it,
  and `eps = 0` is refused. It needs a weakly active row with a zero multiplier, no
  nonzero constraint term anywhere (so the certified route has no stationarity
  scale) and a tiny ridge. A multiplier change `d nu` moves coordinate `i` by
  `|J_ji| d nu`, so it is small only if `|J_ji| d nu <= tol size_i` for every
  touched `i`: the limit should be `tol * min_i size_i / |J_ji|`, a weighted
  minimum, or the record should be tested componentwise against `tol size_i`.
  Not fixed here; the output is opt-in, labelled uncertified and documented as
  possibly wrong.
- The test `test_opaque_jacobian_with_a_cancelling_start_vector_converges` copies
  the draw order of the builder and does not assert that the zero branch of the
  power iteration was reached; if the draw order changes it stays green as a plain
  opaque-Jacobian test. A spy on the estimate would pin it.
- The probe miss at order `10^4` with the default depth is expected but was not
  measured.

## Verification evidence

`tests/test_solution_derivatives_operator.py` (see the notes for the count and
time of the final run). References come from independent routes: exact
`Fraction` Tikhonov solves and closed forms for the regularized part; the dense
route, the Fraction oracle and a sparse Cholesky with free-variable elimination
for the operator part; an exact reflector spectrum of order 40 for the probe
bounds.

- Regularized derivative tends to the exact one as alpha goes to 0; the error
  falls by a factor of about 10 when alpha falls by a factor of 10 and stays
  under the bound.
- Non-KKT records (MI-33 at `x = 0, nu = 0, theta = 5`, `approximate` on it,
  and the singular-Hessian record) are refused; the genuine kink and the
  singular problem's solution set are still differentiated.
- Weakly active and duplicated-row cases: the regularized result exists and is
  labelled uncertified while the certified route refuses.
- Ill-conditioned `K` (cond 1e7, alpha 1e-16): error 1e-8 relative or better
  against exact fractions.
- Operator route agrees with the dense route on MI-31, 32, 33, 35 (status parity
  included), and at order 10^4 agrees with the sparse Cholesky reference within
  1e-7 under both dense guards.
- Honesty: loose Krylov tolerance, iteration cap, non-finite and malformed
  callbacks, a false convergence label and a constraint-block error under a
  large stationarity term are refused.
