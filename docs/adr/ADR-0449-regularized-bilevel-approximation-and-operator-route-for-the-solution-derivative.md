# ADR-0449: Regularized bilevel approximation and an operator route for the solution-derivative certificate

- Status: Accepted (additive: new experimental names in `probstat.numerics.solution_derivatives`; no existing function changes)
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
   error is linear in `alpha` and bounded by `alpha |K^-1|_2^3 |r|_2`. The
   result is a `RegularizedKKTMap` whose certificate
   (`RegularizedDerivativeCertificate`) carries `certified=False`, the
   regularization, the label `uncertified_regularized_approximation`, and, where
   the exact derivative exists, the difference to it. `__post_init__` refuses
   `certified=True`. The common status vocabulary has no "uncertified" entry, so
   these objects carry `solve_status` and `certified`, not `status`.
2. **`BilevelObjective.approximate(theta, regularization=..., weak_rows=...)`**
   is opt-in and separate from `__call__`, which is unchanged. It returns an
   `ApproximateBilevelResult` with the value, the regularized gradient, the exact
   status and gradient (when the certified route succeeds), their difference, the
   regularization, the weak-row policy (`"active"` or `"inactive"`), the inner
   status and the count of inner solves. `certified` is always `False`. At a
   weakly active point the ordinary call refuses and `approximate` still returns
   a labelled value; a point that is not a KKT point within tolerance, or an
   inner solve that did not converge, is still refused.
3. **Operator route** (EQ-IMPL-KKT-009). `operator_kkt_solution_map(problem,
   point, ...)` takes an `OperatorKKTProblem` (callbacks returning sparse
   matrices or operators; `operator_problem_from_dense` adapts a dense
   `KKTProblem`). `K` is a matrix-free symmetric operator built from
   `VStackOperator`, `SelectionOperator` and `ComposedOperator`; tangent and
   adjoint come from MINRES (`probstat.linalg.minres`). No dense `K` is formed,
   and the large tests run under `no_dense_guard`.
4. **What the operator route certifies, and what it does not.**
   - Every solve is accepted only after a normwise residual check computed
     block by block from the unsolved blocks, a code path different from the
     stacked operator. A loose Krylov tolerance or an exhausted iteration cap is
     refused (`breakdown`/`max_iterations`), not trusted.
   - The Newton-correction test (EQ-IMPL-KKT-007) is run, as in the dense route.
   - A Lanczos probe on `K^2` (its null eigenvalue sits at the edge of the
     spectrum) gives `sigma_max_lower` and `sigma_min_upper`. Because
     `|Kv|/|v| <= |K|_2` and `|Ku|/|u| >= sigma_min` hold for any vectors, the
     condition number `sigma_max_lower / sigma_min_upper` is a rigorous lower
     bound in exact arithmetic and a rank deficiency witness
     (`sigma_min_upper <= singular_tolerance * sigma_max_lower`) is a proof of
     singularity up to rounding. The value is labelled
     `OPERATOR_CONDITION_METHOD` and is an estimate, never a bound from above.
   - Absence of a witness proves nothing. The certificate says so
     (`singular_witness=False` is "none found", not "nonsingular").
   - There is no inertia without a factorization, so
     `second_order_sufficient=None`.
5. **Probe depth is a measured limit.** On a duplicated active row the probe
   needs a number of steps comparable to the order of `K`: at order 300 it gave
   `sigma_min_upper` 0.077 after 30 steps, 5e-5 after 60 and 1e-10 after 100. At
   order 10^4 the default 30 steps does not expose a null vector. The default is
   kept (cost is dominated by `K` products, 0.07 to 0.14 s each at 10^4) and
   `probe_steps` is a parameter; the witness is shown in the tests at order 60
   with 80 steps.
6. **Rejected: a truncated MINRES inverse-iteration probe.** On a singular `K`
   it appeared to find a null vector at 100 iterations and lost it at 300
   (MINRES converges to the least-squares solution, which ignores the null
   space). It was replaced by the Lanczos probe above.

## Consequences

- The certified route is unchanged; `BilevelObjective.__call__` is unchanged.
- A regularized derivative can be wrong. On the quartic MI-34 (`R_theta d = 0`
  with derivative 1) the approximation returns 0. This is why it is labelled and
  never certified; the difference to the exact derivative is reported where it
  exists, but at a point where the exact one does not exist nothing in the
  result says how large the error is.
- The operator route cannot prove nonsingularity or sufficiency of second
  order; it can only refuse when it finds evidence, and when a solve or the
  residual test fails.
- New names are exported from `probstat.numerics` (experimental).

## Verification evidence

`tests/test_solution_derivatives_operator.py` (36 tests, about 34 s).
References come from independent routes: exact `Fraction` Tikhonov solves and
closed forms for the regularized part; the dense route, the Fraction oracle and a
sparse Cholesky with free-variable elimination for the operator part.

- Regularized derivative tends to the exact one as alpha goes to 0; the error
  halves when alpha halves (ratio about 2) and stays under the bound.
- Weakly active and duplicated-row cases: the regularized result exists and is
  labelled uncertified while the certified route refuses.
- Operator route agrees with the dense route on MI-31, 32, 33, 35 (status
  parity included), and at order 10^4 agrees with the sparse Cholesky reference
  within 1e-7 under `no_dense_guard`.
- Honesty: loose Krylov tolerance, iteration cap, non-finite and malformed
  callbacks are refused.
