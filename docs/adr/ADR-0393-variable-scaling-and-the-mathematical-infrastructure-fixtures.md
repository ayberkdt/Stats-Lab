# ADR-0393: Variable and constraint scaling, contract test helpers and the MI fixture oracles

- Status: Accepted (one new experimental module; no existing function changes)
- Date: 2026-12-04

## Context

The mathematical-infrastructure specification (documents 01 to 13) asks for a
variable-scaling helper, shared test helpers (Taylor remainder scan, wrong
transpose probe, a guard against dense materialization, operator-call counts),
independent expected values for its fixtures M01 to M58, and a ledger. The
fixtures are written MI-01 to MI-58 here because `M01` to `M23` already name
measurement benchmark rows.

A search of `src/probstat/{linalg,numerics,optimization,inverse}` for
`def .*scal` found no variable-scaling helper. The existing building blocks
that were reused are `linalg.adjoint_test`, `linalg.materialize`,
`linalg.CountingOperator`, `numerics.value_and_hvp`, `value_and_vjp`,
`jacobian_vector_product` and `gradient`. The existing library results that
the oracles are compared with are listed in the ledger.

## Decision

1. **Module.** `probstat.numerics.variable_scaling` (registered experimental in
   `MODULE_STABILITY`, exported from `probstat.numerics`):
   `VariableScaling(scales)` and `ConstraintScaling(row_scales,
   objective_scale=1.0)`, both frozen. Scales must be positive and finite; a
   product that overflows is refused rather than returned as infinity.
2. **Variable scaling** (EQ-NUM-SCALE-001, derived here). For `x = S z`:
   `g_z = S g_x`, `H_z = S H_x S`, `J_z = J_x S`, `H_z v = S H_x (S v)`; the
   objective value is unchanged and the unscaled gradient is `S^-1 g_z`.
3. **Constraint scaling and multipliers** (EQ-NUM-SCALE-002, derived here).
   With scaled constraints `T c`, objective factor `omega > 0` and scaled
   Jacobian `T J S`, the scaled stationarity residual is `omega S (g_x + J'
   lambda)` for `lambda = T lambda_hat / omega`; the same map serves
   inequality multipliers. `ConstraintScaling.multipliers_to_physical` and
   `multipliers_to_scaled` implement it, `VariableScaling.stationarity_to_scaled`
   maps a residual.
4. **Test helpers** (`tests/linalg_helpers.py`, not part of the package):
   `taylor_scan` and `hessian_vector_scan` (remainder tables over `h = 2^-j`
   with slopes, and an exact flag for remainders that vanish), `adjoint_probe`
   (the library's `adjoint_test` over a deterministic and several seeded pairs),
   `no_dense_guard` (a context manager that replaces `materialize` in every
   `probstat` module that holds it, records and refuses calls above an
   allowance and restores it on exit), `counted` and `assert_call_budget`.
   The guard does not patch a name that a module outside `probstat` imported by
   itself; the tests call `probstat.linalg.materialize` through the package.
5. **Oracles** (`tests/math_infra_oracles.py`): one function per fixture,
   standard library only (checked by a syntax-tree test and a clean
   interpreter), with exact `Fraction` values or 60-digit `Decimal`
   evaluations and the derivation in a comment. Where the specification names
   a fixture without data (MI-11, MI-36, and others) the oracle fixes
   concrete data. Self-checks run when a fixture is built, for example the
   linear programme of MI-56 is solved both by a greedy rule and by vertex
   enumeration, the KL worst case of MI-57 by two independent bisections with
   a dual gap below 1e-40, and the Krylov iterates of MI-07 to MI-09 in exact
   arithmetic.
6. **Contract tests** (`tests/test_math_infra_contracts.py`): MI-01, MI-02,
   MI-03 and MI-05 against the existing interfaces; MI-04 against the new
   module through four routes (exact values, Taylor scan, forward-mode and
   reverse-over-forward derivatives of the scaled function, and an exact
   solve of the scaled MI-18 KKT system mapped back to `x = (2, 1)`,
   `lambda = -4`); comparisons of the oracles with CG and preconditioned CG,
   MINRES, LSQR, CVaR, the Gaussian chance margin and the Clopper-Pearson
   bound; a ledger consistency test.

## Consequences

- A tolerance on `g_z` is not a tolerance on `g_x`; the helper converts in
  both directions and the tests show the wrong direction fails the scan.
- The multiplier map depends on `omega`: with the objective scaled by 5 and a
  row scale `t`, the multiplier `-4` is `-4 * 5 / t` in scaled units.
- The stale-cache case of MI-05 does not apply to `numerics` (no evaluation
  cache). It applies to `inverse.benchmark_orbit.TwoBodyRangeModel`, whose
  cache is keyed on the point only: assigning the public `mu` after a call at
  the same point returns the old sensitivities. This is recorded as an expected
  failure and reported; the model is not changed here.
- The derivative capability record of document 01 is served by the gradient
  providers for gradients only; no provider declares JVP, VJP or HVP support
  (ledger, MR-01-04). Nothing was added.
- Not covered: sparse storage, GMRES, KKT and optimization solvers, manifolds,
  stochastic and robust optimization. Their oracles exist and are
  self-checked, but no library routine is compared with them yet (the ledger
  marks them `not implemented`).
- The library's `normal_linear_chance_margin` is the margin of `P(a'x <= b) >=
  1 - eps` (non-negative when feasible); the MI-54 oracle uses `a + b'mu + z
  sigma` (non-positive when feasible). The test maps between them.

## Verification evidence

Commands from the repository root with `PYTHONPATH="src;tests"` (base 63c6e0a5).

- `python -m unittest tests.test_math_infra_contracts`: 60 tests, OK with 1
  skipped (the `PROBSTAT_SLOW=1` case at n = 100000) and 1 expected failure
  (the stale orbit cache), on Windows Python 3.12.1, 3.11.15 and 3.13.14
  (about 20 s each).
- Negative controls (kept out of the commit, results in the package notes):
  a gradient map that divides by `S`, a multiplier map without `omega`, a
  transpose with one wrong sign, and code that materializes under the guard each
  fail at least one test.
- `ruff check` and `ruff format --check` on the new files; `mypy` on
  `variable_scaling.py` under the repository's strict settings.
- `tests/test_documentation_contract.py`, `tests/test_architecture.py`,
  `tests/test_stability.py`, `tests/test_api_reference.py`,
  `tests/test_math_reference.py` and `tests/test_oracle_registry.py` pass; the
  API reference, signature snapshot and math reference were regenerated.
