# ADR-0388: Matrix-free Levenberg-Marquardt from Jacobian products and an audit of the trust-region subproblem

- Status: Accepted (experimental API)
- Date: 2026-12-04

## Context

The only nonlinear least-squares routine of `uncertis.numerics.optimize` is the
dense `least_squares`: it forms the Jacobian by central differences or from a
callback and builds `J'J` (EQ-OPT-LM-001). The matrix-free Gauss-Newton of
`inverse.gauss_newton_krylov` (EQ-INV-GN-004) already solves the linearized
step with LSQR or CGLS without forming `J'J`, but for a fixed regularization
weight with an Armijo line search; it has no adaptive damping, no record of
accepted and rejected attempts, and it lives in layer 4, so
`uncertis.numerics.optimize` (layer 1) cannot import it. Document 04 of the
mathematical-infrastructure proposal (acceptance rows MI-14 to MI-17) asks for
a damped operator route that keeps the dense LM as the reference, and for an
audit of `steihaug_cg` / `trust_region_newton_cg` against MI-14.

## Decision

1. **New module** `uncertis.numerics.optimize.least_squares.operator_least_squares` (experimental),
   leaving `nonlinear_least_squares.py`, `trust_region.py` and
   `inverse/gauss_newton.py` unchanged. Public names: `operator_least_squares`,
   `OperatorLeastSquaresResult`, `OperatorLMIteration`, `jacobian_operator`,
   `derivative_product_callbacks`.
2. **Inputs.** `residual(x)`, `jvp(x, v) = J(x) v` and `vjp(x, w) = J(x)' w`.
   `derivative_product_callbacks(function)` builds the three from one function
   written for the existing derivative products
   (`numerics.jacobian_vector_product`, `numerics.value_and_vjp`); nothing is
   differenced. `jacobian_operator` wraps the pair as a `CallbackOperator` so
   that `numerics.linalg.adjoint_test` can check the two callbacks against each other.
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
   is taken iff `rho = (F(x) - F(x + p)) / pred > acceptance` and the actual
   reduction exceeds the rounding floor `16 eps F` of EQ-OPT-TR-003; when
   `pred` itself is at or below the floor the ratio is unresolved (recorded
   as `nan`, `resolved = False`), the step is taken only if `F` did not rise
   above the floor and `lambda` is kept. `lambda` is
   divided by `damping_decrease` for `rho > 3/4`, multiplied by
   `damping_increase` for `rho < 1/4` or after a rejection. The thresholds are
   those of the trust-region ratio test (EQ-OPT-TR-003); the factors (10 and 10)
   follow the dense `least_squares` and are defaults of this module, not
   published constants.
5. **Result.** `OperatorLeastSquaresResult` carries `x`, `residual`, `engineering.cost`,
   `residual_norm` and the normal-residual norm `||J'r||` all evaluated at the
   returned point (never a stale trial), `iterations` (accepted) and
   `attempts`, `converged`, `stop_reason` (`gradient`, `step`, `max_iterations`,
   `budget`, `damping_exhausted`, `small_step`, `inconsistent_derivatives`,
   `nonfinite`), a `status` from the specification's list (`converged`,
   `max_iterations`, `budget_exhausted`, `stagnation`, `invalid_structure`,
   `nonfinite`), the per-attempt history, and the counts of residual
   evaluations, JVP and VJP products (the VJP count includes the gradient at
   `x0`, the JVP count the probe at `x0`), inner iterations and rejected
   steps. `converged` is true only for `gradient` and `step`; `step` is
   reported only after an accepted small step whose ratio was resolved and at
   least `1/4`, otherwise the same stop is `small_step` (stagnation). A
   review found that without this a wrong VJP could end as "converged" at a
   non-stationary point through steps taken in rounding noise or through
   repeated accepted ratios near `0.006`; both now end as stagnation. No field claims
   the rank of `J` or the uniqueness of the minimizer; the largest inner
   condition estimate is reported as a lower bound only.
6. **Adjointness check.** At every attempt `r'(J p)` is compared with
   `g'p`, scaled by `||r|| ||J p|| + ||g|| ||p||` (the scale of
   `adjoint_test`); all four quantities are already at hand, so the check
   costs nothing, and one probe `J v` at `x0` with `v = 1/sqrt(n)` catches a
   VJP that vanishes there. A mismatch above `adjoint_tolerance` (default
   `1e-6`, `None` disables) ends the run with `inconsistent_derivatives`
   (status `invalid_structure`, not converged). It is a refusal, not a
   warning flag, because a wrong adjoint makes every later statement of the
   result (gradient norm, acceptance, "converged") meaningless; the cost of a
   false alarm is the user's `adjoint_tolerance`, for example when the
   products are themselves finite differences of accuracy near `1e-6`. The
   check detects a wrong adjoint along the probed directions; it is not a
   proof (use `adjoint_test`). The largest mismatch is returned as
   `max_adjoint_mismatch`.
7. **Audit of the trust-region code.** MI-14
   (`f = -x^2/2` at `x = 1`, radius `0.5`): `steihaug_cg` returns the step
   `+0.5` with reason `negative_curvature` and predicted reduction `5/8` (the
   exact value, computed with `Fraction` in the test); `trust_region_newton_cg`
   records the same first attempt (`rho = 1`) and never reports convergence on
   the unbounded objective. A two-dimensional indefinite case matches an
   independent CG replay with a bisected boundary root. A zero gradient at a
   saddle stops with `"gradient"`: first-order stationarity only, which the
   existing docstring states. MI-14 itself holds. Extending the audit found
   one defect in `trust_region._boundary_tau`: `b*b - 4*a*c` overflowed once
   the product of the direction norm and the radius exceeded about `1e154`,
   making the step norm `inf`, the radius `inf`, and the next
   `steihaug_cg` call raise `ValueError: radius must be finite` (MI-14
   objective, `max_radius = 1e300`, raised at attempt 259). The fix rescales
   `z`, `d` and the radius by a common power of two when the largest entry
   exceeds `1e50`; `tau` is invariant under that scaling and below the
   threshold the computation is the same code as before, so every existing
   result is bit-identical (the existing trust-region tests pass unchanged).
   Regression tests: `TestTrustRegionBoundaryOverflow` fails on the base
   code and passes now. With a user objective written with `**` an
   `OverflowError` of the objective itself can still occur far beyond that
   point; that is the caller's function, not the library.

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
- A rank-deficient problem converges to a point of the solution set: for a
  linear residual the solution nearest to `x0` in `||D (x - x0)||`, since LSQR
  from zero on `J D^-1` gives steps in the range of `D^-2 J'` (the row space
  of `J` only for `D = I`); test: `A = [[1,1],[1,1],[0,0]]`, `b = (1,3,1)`,
  `D = (1, 2)` gives `(1.6, 0.4)`, not `(1, 1)`. The result does not say the
  minimizer is unique.
- `min_damping` above `initial_damping` is refused (a "decrease" would
  otherwise raise `lambda`).

## Verification evidence

Commands run at the repository root (base 63c6e0a5), with
`PYTHONPATH="src;tests"`:

- `python -m pytest tests/test_operator_least_squares.py -q -p no:cacheprovider`:
  41 passed, 1 skipped (the slow-tier case `n = 10^5`) after the review fixes.
- `UNCERTIS_SLOW=1 python -m unittest tests.test_operator_least_squares.TestMatrixFree.test_matrix_free_n_100000`:
  passes in 11.8 s.
- Python 3.11.15: `python -m unittest tests.test_operator_least_squares`:
  28 tests, OK (skipped 1).
- MI-15 from `x0 = 1`: `x = 2.000000000000001`, cost `6.7e-30`, 5 accepted
  attempts, no rejection, 6 residual evaluations, 21 JVP (including the probe at
  `x0`) and 16 VJP products
  (counts equal an independent wrapper counter); dense `least_squares` with the
  analytic Jacobian: `x = 2.0000000000000013`, 5 iterations, 12 evaluations.
- Rosenbrock residuals from `(-1.2, 1)`: `x = (0.9999999978, 0.9999999956)`,
  51 attempts, 23 rejected. Extended Rosenbrock, `n = 20`: largest coordinate
  error `4.4e-9`.
- `n = 10^4` diagonal problem: 3 attempts, 12 inner iterations, 21 JVP and 19
  VJP products before the added probe (22 and 19 now), largest error
  `8.4e-10`. These counts are a property of the fixture (four distinct
  Jacobian values, so LSQR ends within four iterations), not of the method.
  Traced peak memory (tracemalloc, real bytes) is 709,597 at `n = 1000` and
  2,796,168 at `n = 4000` (about 700 bytes per parameter, about 22 vectors of
  Python-float tuples at roughly 32 bytes per entry); the ratio 3.94 is linear
  growth (quadratic would give 16), and a dense float matrix alone would be
  `8 n^2` bytes.
- Negative controls (mutants kept out of the commit), each failed at least one
  test: sign of the predicted reduction flipped, damping not square-rooted,
  `D^-1` missing in the transpose product, step not unscaled by `D^-1`, step
  always accepted, the decrease threshold `3/4` changed to `1/4`, the
  acceptance threshold ignored, `lambda` not raised after an accepted
  `rho < 1/4`, `"step"` always counted as converged, the dot test switched
  off. The variant without the rounding floor alone is not caught by any
  test (the `last_good` rule already ends such runs as `small_step`); the
  floor is kept as the documented EQ-OPT-TR-003 rule.
- `ruff check` and `ruff format --check` on the new module, the new test and
  the edited `__init__.py`; `mypy --strict` on the new module.
- `python -m pytest tests/test_documentation_contract.py tests/test_architecture.py tests/test_stability.py tests/test_api_reference.py tests/test_math_reference.py tests/test_oracle_registry.py tests/test_operator_least_squares.py -q -p no:cacheprovider`:
  110 passed, 1 skipped, 7744 subtests passed (the skip is the slow tier).
  After the review fixes, with `tests/test_trust_region_newton.py` added:
  146 passed, 1 skipped, 7744 subtests passed; Python 3.11.15
  `python -m unittest tests.test_operator_least_squares tests.test_trust_region_newton`:
  64 tests, OK (skipped 1).

## References

[REF-NOCEDAL-WRIGHT-2006] (classical, not read), [REF-MORE-1978] (classical,
not read), [REF-PAIGE-SAUNDERS-1982], [REF-FONG-SAUNDERS-2011],
[REF-GRIEWANK-WALTHER-2008] (existing keys; no new bibliography entry).
