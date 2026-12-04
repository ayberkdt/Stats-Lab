# ADR-0388: Matrix-free Levenberg-Marquardt from Jacobian products and an audit of the trust-region subproblem

- Status: Accepted (experimental API)
- Date: 2026-12-04

## Context

The only nonlinear least-squares routine of `probstat.optimization` is the
dense `least_squares`: it forms the Jacobian by central differences or from a
callback and builds `J'J` (EQ-OPT-LM-001). The matrix-free Gauss-Newton of
`inverse.gauss_newton_krylov` (EQ-INV-GN-004) already solves the linearized
step with LSQR or CGLS without forming `J'J`, but for a fixed regularization
weight with an Armijo line search; it has no adaptive damping, no record of
accepted and rejected attempts, and it lives in layer 4, so
`probstat.optimization` (layer 1) cannot import it. Document 04 of the
mathematical-infrastructure proposal (acceptance rows MI-14 to MI-17) asks for
a damped operator route that keeps the dense LM as the reference, and for an
audit of `steihaug_cg` / `trust_region_newton_cg` against MI-14.

## Decision

1. **New module** `probstat.optimization.operator_least_squares` (experimental),
   leaving `nonlinear_least_squares.py`, `trust_region.py` and
   `inverse/gauss_newton.py` unchanged. Public names: `operator_least_squares`,
   `OperatorLeastSquaresResult`, `OperatorLMIteration`, `jacobian_operator`,
   `derivative_product_callbacks`.
2. **Inputs.** `residual(x)`, `jvp(x, v) = J(x) v` and `vjp(x, w) = J(x)' w`.
   `derivative_product_callbacks(function)` builds the three from one function
   written for the existing derivative products
   (`numerics.jacobian_vector_product`, `numerics.value_and_vjp`); nothing is
   differenced. `jacobian_operator` wraps the pair as a `CallbackOperator` so
   that `linalg.adjoint_test` can check the two callbacks against each other.
3. **Step (EQ-OPT-OLM-001, derived here).** With `q = D p` the damped problem
   `min ||J p + r||^2 + lambda ||D p||^2` is the damped least-squares problem of
   the operator `J D^-1` with right-hand side `-r` and damping `sqrt(lambda)`.
   It is solved by the existing `lsqr` (or `lsmr`) from the zero start, and
   `p = D^-1 q`. `J'J` and the stacked operator `[J; sqrt(lambda) D]` are never
   formed. `D` defaults to the identity; the classical Marquardt scaling by
   column norms needs `n` products and is not computed (an optional `scaling`
   vector is accepted instead).
4. **Gain ratio (EQ-OPT-OLM-002, derived here).** `pred = -g'p - 1/2 ||J p||^2`,
   equal to `1/2 (||r||^2 - ||r + J p||^2)` by expanding the square, is the
   exact model decrease of the inexact step; it costs one `J p` product. A
   step with `pred <= 0` or non-finite `pred` is refused without a trial. A
   trial with a non-finite residual is a rejection (never clipped). The step
   is taken iff `rho = (F(x) - F(x + p)) / pred > acceptance`; `lambda` is
   divided by `damping_decrease` for `rho > 3/4`, multiplied by
   `damping_increase` for `rho < 1/4` or after a rejection. The thresholds are
   those of the trust-region ratio test (EQ-OPT-TR-003); the factors (10 and 10)
   follow the dense `least_squares` and are defaults of this module, not
   published constants.
5. **Result.** `OperatorLeastSquaresResult` carries `x`, `residual`, `cost`,
   `residual_norm` and the normal-residual norm `||J'r||` all evaluated at the
   returned point (never a stale trial), `iterations` (accepted) and
   `attempts`, `converged`, `stop_reason` (`gradient`, `step`, `max_iterations`,
   `budget`, `damping_exhausted`, `nonfinite`), a `status` from the
   specification's list (`converged`, `max_iterations`, `budget_exhausted`,
   `stagnation`, `nonfinite`), the per-attempt history, and the counts of
   residual evaluations, JVP and VJP products, inner iterations and rejected
   steps. `converged` is true only for `gradient` and `step`. No field claims
   the rank of `J` or the uniqueness of the minimizer; the largest inner
   condition estimate is reported as a lower bound only.
6. **Audit of the trust-region code (tests only, no source change).** MI-14
   (`f = -x^2/2` at `x = 1`, radius `0.5`): `steihaug_cg` returns the step
   `+0.5` with reason `negative_curvature` and predicted reduction `5/8` (the
   exact value, computed with `Fraction` in the test); `trust_region_newton_cg`
   records the same first attempt (`rho = 1`) and never reports convergence on
   the unbounded objective. A two-dimensional indefinite case matches an
   independent CG replay with a bisected boundary root. A zero gradient at a
   saddle stops with `"gradient"`: first-order stationarity only, which the
   existing docstring states. No defect was found.

Not done (stated, not hidden): bound constraints, robust losses, Marquardt
column scaling, a preconditioner for the inner solver, FGMRES-type inner
solvers, and an inexact-Newton forcing rule for the inner tolerance (the inner
`atol`/`btol` are fixed).

## Consequences

- The dense `least_squares` is untouched and remains the reference; the two
  agree on the fixtures below.
- `gauss_newton_krylov` stays the route for penalized inverse problems with a
  fixed regularization weight; the new function is the route for plain
  least squares with adaptive damping from plain callbacks.
- `initial_damping` is absolute, so badly scaled parameters need `scaling`;
  the relative gradient test of the stop rule cannot see a weak parameter
  (test `test_mi16_ill_scaled_quadratic_with_and_without_scaling` shows a
  stop with a wrong weak parameter without scaling, and the exact answer with
  it).
- A rank-deficient problem converges to the point of the solution set reached
  from `x0` by steps in the row space of `J` (LSQR from zero); the result does
  not say the minimizer is unique.

## Verification evidence

Commands run at the repository root (base 63c6e0a5), with
`PYTHONPATH="src;tests"`:

- `python -m pytest tests/test_operator_least_squares.py -q -p no:cacheprovider`:
  27 passed, 1 skipped (the slow-tier case `n = 10^5`).
- `PROBSTAT_SLOW=1 python -m unittest tests.test_operator_least_squares.TestMatrixFree.test_matrix_free_n_100000`:
  passes in 11.8 s.
- Python 3.11.15: `python -m unittest tests.test_operator_least_squares`:
  28 tests, OK (skipped 1).
- MI-15 from `x0 = 1`: `x = 2.000000000000001`, cost `6.7e-30`, 5 accepted
  attempts, no rejection, 6 residual evaluations, 20 JVP and 16 VJP products
  (counts equal an independent wrapper counter); dense `least_squares` with the
  analytic Jacobian: `x = 2.0000000000000013`, 5 iterations, 12 evaluations.
- Rosenbrock residuals from `(-1.2, 1)`: `x = (0.9999999978, 0.9999999956)`,
  51 attempts, 23 rejected. Extended Rosenbrock, `n = 20`: largest coordinate
  error `4.4e-9`.
- `n = 10^4` diagonal problem: 3 attempts, 12 inner iterations, 21 JVP and 19
  VJP products, largest error `8.4e-10`; the tracemalloc peak at `n = 2000` is
  86.5 vectors of length `n` (a dense matrix would be `n` such vectors).
- Negative controls (mutants kept out of the commit), each failed at least one
  test: sign of the predicted reduction flipped, damping not square-rooted,
  `D^-1` missing in the transpose product, step not unscaled by `D^-1`, step
  always accepted.
- `ruff check` and `ruff format --check` on the new module, the new test and
  the edited `__init__.py`; `mypy --strict` on the new module.
- `python -m pytest tests/test_documentation_contract.py tests/test_architecture.py tests/test_stability.py tests/test_api_reference.py tests/test_math_reference.py tests/test_oracle_registry.py tests/test_operator_least_squares.py -q -p no:cacheprovider`:
  110 passed, 1 skipped, 7744 subtests passed (the skip is the slow tier).

## References

[REF-NOCEDAL-WRIGHT-2006] (classical, not read), [REF-MORE-1978] (classical,
not read), [REF-PAIGE-SAUNDERS-1982], [REF-FONG-SAUNDERS-2011],
[REF-GRIEWANK-WALTHER-2008] (existing keys; no new bibliography entry).
