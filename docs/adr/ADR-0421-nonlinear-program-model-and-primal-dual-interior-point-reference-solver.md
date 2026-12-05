# ADR-0421: Nonlinear program model and a primal-dual interior-point reference solver

- Status: Accepted (two new experimental modules; no existing function changes)
- Date: 2026-12-04

## Context

The mathematical-infrastructure specification (document 06) asks for a
transparent reference solver for constrained nonlinear programs with one sign
convention, evaluation budgets, scaled and unscaled KKT diagnostics, and a
failure vocabulary in which an unknown or failed state never reads as success.
The library had an equality-constrained QP (`numerics.optimize.convex.equality_qp`, ADR-0386) with
`L = f + lambda'(A x - b)` and bound-constrained quasi-Newton methods, but no
problem model with inequality constraints and no solver for them.

Existing building blocks that are reused: `numerics.linalg.symmetric_indefinite_factorization`
and `numerics.linalg.assemble_kkt_matrix` (inertia of the reduced system, ADR-0386),
`numerics.ConstraintScaling` (the multiplier map `lambda = T lambda_hat`,
ADR-0393), `numerics.linalg.symmetric_eigen` and `solve_spd`, and the result conventions
of `numerics.optimize.results` (`NLPResult` extends `OptimizationResult` as
`LBFGSResult` does). Sequential quadratic programming is not part of this
record (it needs the inequality QP of the next package).

## Decision

1. **Problem model** (`uncertis.numerics.optimize.constrained.nlp`, EQ-OPT-NLP-001):
   `NonlinearProblem` (objective, gradient, optional exact Hessian, at most
   one equality block and one inequality block, bounds, variable and objective
   scales, a budget on the total number of callback evaluations),
   `ConstraintBlock` (value, a dense Jacobian or `jvp`/`vjp` products from
   which the dense Jacobian is formed column or row by row, a weighted Hessian
   `sum w_i grad^2 c_i`, row scales, a `linear` declaration), one sign
   convention `L = f + lambda'c + nu'g`, `nu >= 0`, bound multipliers `nu_up`
   (for `x <= u`) and `nu_lo` (for `l <= x`). `CountedProblem` counts every
   callback by kind, enforces the budget, turns `ValueError`/`ArithmeticError`
   and non-finite values into `NLPEvaluationError` (a point outside the
   domain) and stacks the bounds as inequality rows. `nlp_kkt_residual`
   returns the five unscaled components (stationarity, equality violation,
   inequality violation, dual sign violation, complementarity) and their scaled
   counterparts (formulas in EQ-OPT-NLP-001); `check_problem_derivatives`
   compares the callbacks with central differences and reports the Hessian
   asymmetry. A missing Hessian callback is refused (status `unsupported`),
   never replaced by an approximation.
2. **Solver** (`uncertis.numerics.optimize.constrained.interior_point.minimize_interior_point`,
   EQ-OPT-NLP-002, EQ-OPT-NLP-003): primal-dual barrier Newton steps on the
   slack form `g + s = 0`; the eliminated symmetric system is factored by the
   symmetric indefinite factorization and must have inertia `(n, m, 0)`; if it
   has not, `gamma` (dual shift, `1e-8`) and then `delta` (primal shift, from
   `1e-4`, factor 100 then 8) are raised and every shift is recorded; fraction
   to the boundary on `s` and `nu`; a monotone barrier parameter; backtracking
   on an l1 merit function with an Armijo test against an upper model of the
   directional derivative (not clipped at zero; a step whose model is not
   negative is not line searched); a trial with a domain failure or a
   non-finite value is rejected and the last valid state kept; one reset of
   `nu` to `mu/s` after a failed line search, then `stagnation`. The dual
   shift `gamma` is used only when the unshifted factorization met a zero
   pivot or a zero eigenvalue (a rank-deficient `Jc`). The start may be infeasible. The
   stopping test is on the scaled ORIGINAL KKT residual of the returned point;
   the barrier residual is reported next to it.
3. **Scaling.** `constraint_scaling="row_norm"` solves with rows divided by the
   largest entry of their Jacobian row at the start (`T`), and maps the
   multipliers back with `numerics.ConstraintScaling` (`lambda = T lambda_hat /
   omega`); the default `"none"` uses the block scales of the problem. The
   objective scale `omega` scales the objective of the solve (gradient and
   Hessian) and every scaled residual. The divisors `s_d`, `s_c` of the scaled
   stopping test are computed from the multipliers of the SCALED problem
   (`omega lambda / t`), and a gradient-relative bound on the raw stationarity
   (`omega max_j s_j |r_j| / max(1, omega max_j s_j |grad f_j|)`, with no
   division by `s_d`) is part of the test. Both the scaled and the unscaled
   residuals are returned, with the row scales that were used
   (`NLPResult.equality_scales`, `inequality_scales`; `nlp_kkt_residual`
   accepts them).
4. **Infeasibility** (EQ-OPT-NLP-004): for blocks declared `linear` a
   Gauss-Newton minimization of `1/2 ||(c, [g]_+)||^2` produces a violation
   vector `y`. It is projected, in exact rational arithmetic on the stored
   floats, onto the null space of `A'` restricted to its support (rows whose
   projected `y_in` is negative leave the support). Only a rational `y` with
   `y_in >= 0`, `A'y = 0` EXACTLY and `b'y > 0` gives `infeasible_certified`
   (a Farkas certificate: a feasible `x` would give `b'y <= -(A'y)'x = 0`). A
   vector that passes only compensated sums (`||A'y||` below `1e-10` of the sum
   of absolute terms) proves infeasibility only in the box `||x||_inf < b'y /
   ||A'y||_1`: two nearly parallel rows `x + y + 1 <= 0`, `-x - (1 + d) y <= 0`
   (`d = 1e-10`) have such a vector although the system is feasible. That is
   evidence, attached to the result with the radius of its box, and the status
   is `suspected_infeasible`. For other problems that end without convergence,
   a Levenberg-Marquardt reduction of the violation from the last valid iterate
   that stops at a positive stationary value gives `suspected_infeasible`, and
   nothing else does.
5. **Diagnostics** (`NLPDiagnostics`, decide no status): strongly and weakly
   active rows (tolerance on the scaled slack and multiplier), whether strict
   complementarity holds, the numerical rank and smallest singular value of the
   Jacobian of the equality and active rows normalised by their length at the
   start, an LICQ flag, the spread of the start row norms, the number of
   iterations that needed a shift and the largest shifts, and
   `derivative_claim == "none"`: convergence is not a statement that the
   solution map is differentiable.
6. **Registration.** `numerics.optimize.constrained.nlp` and `numerics.optimize.constrained.interior_point` are
   registered experimental; the names are exported from `uncertis.numerics.optimize`.

Expected values of the fixtures (derived here; the tests check each in exact
`Fraction` arithmetic or recompute the residual from the returned values):

| Fixture | Problem | KKT point | Derivation |
|---|---|---|---|
| MI-23 | `min (x-2)^2`, `x - 1 <= 0` | `x = 1`, `nu = 2`, `f = 1` | `2(x-2) + nu = 0`; `nu = 0` gives `x = 2`, infeasible, so the row is active: `x = 1`, `nu = 2 > 0`; convex, so global |
| MI-24 | `min x^2 + y^2`, `x + y - 1 = 0` | `(1/2, 1/2)`, `lambda = -1` | `2x + lambda = 2y + lambda = 0`, `x + y = 1`; convex |
| MI-25 | `min (x-2)^2 + y^2`, `x^2 + y^2 - 1 <= 0` | `(1, 0)`, `nu = 1` | stationarity `(2(x-2) + 2 nu x, 2y + 2 nu y) = 0`; `y = 0`, active row gives `x = 1`, `-2 + 2 nu = 0`; Lagrangian Hessian `2I + 2 nu I = 4I` (a check in the test); convex with Slater point, so global |
| MI-26 | `min x^2`, `x^2 - 1 = 0` | `x = +-1`, `lambda = -1` | `f = 1` at both feasible points; `2x + 2 lambda x = 0` gives `lambda = -1`; the Lagrangian Hessian `2 + 2 lambda` is `0` (the null space of `Jc = 2x` is `{0}`, so the second-order condition is empty); no uniqueness |
| MI-27 | `1 - x <= 0`, `x <= 0` | infeasible | `y = (1/2, 1/2) >= 0`, `A'y = -1/2 + 1/2 = 0`, `b'y = 1/2 > 0` |
| MI-28 | `min x^2`, `x^2 = 0` | `x = 0`, `Jc = 2x = 0` | stationarity `2x + 2 lambda x = 0` holds at `x = 0` for every `lambda`: the multiplier is not determined, LICQ fails; Newton on `c = x^2` halves `x` per step |
| MI-29 | `min -log x`, `0 < x <= 2` | `x = 2`, `nu = 1/2` | `-1/x + nu = 0` at the active bound; `-log x` is convex on `x > 0`, so global |
| MI-30 | `min x1^2/2 + (x2-1)^2/2`, `x1 + x2 = 1` twice (the second row times `1e-6` or `1`), `x1 >= 0` | `(0, 1)`, bound multiplier `0` | `(0, 1)` is the unconstrained minimizer and is feasible; the bound is weakly active; only `lambda_1 + s lambda_2` (`s` the scale of the second row) is determined; this is the problem of the oracle `mi_30` and of the test |

## Consequences

- Reference scope only: dense, small, exact Hessians, a merit function without a
  second-order correction or a restoration phase. A nonconvex problem gives a
  local KKT point, never a global minimizer. The Maratos effect and some
  infeasible starts can end in `stagnation`; the tests do not claim otherwise.
- Accuracy under a weakly active bound is limited to about `sqrt(mu)`: in MI-30
  (the problem of the table, started at `(2, 3)`, tolerance `1e-8`) the
  returned point is `x1 = 4.0e-5`, `x2 - 1 = -4.0e-5`, the multiplier of the
  bound is `8.0e-5` and the scaled residual `3.2e-9`, for both row scales and
  both scaling modes (15 accepted steps; the dual shift `1e-8` is used because
  the duplicated rows are rank deficient).
- Rows far from order one. With the divisors computed from the scaled
  multipliers, the documented remedies work: `min (x-2)^2`, `e (x-1) <= 0`
  with `e = 1e-12` (`x = 1`, `nu = 2e12`) converges to `x = 1 - 1.3e-9` with
  `"row_norm"` or with the block scale `1e12`, and a vector like `x = 0.99`,
  `nu = 1e11` has the scaled stationarity `1.92` (it was divided by `s_d =
  1e9` before). For `min x`, `1e-6 (1-x) <= 0` (`x = 1`, `nu = 1e6`) the
  default tolerance converges to `x = 1` with either scaling, while the
  tolerance `1e-3` with `"none"` stops at `x = -0.47`: the multiplier is
  right, the violation `1.5e-6` is below the tolerance and the raw
  complementarity `1.47` is divided by `s_c = 1e4`; `"row_norm"` stops at
  `x = 1.00015`. The unscaled components are returned next to the scaled ones
  (tests `test_tiny_row_needs_scaling` and
  `test_tiny_rows_never_converge_far_from_the_solution`).
- A tiny objective is converged in its own units. `min 1e-10 (x-2)^2`,
  `x <= 1` from `x0 = -3` stops at `x = -3.45` with the default (the gradient
  `1e-9` is below the tolerance `1e-8` everywhere); the message then says that
  the scaled objective gradient is below the tolerance at the start and the end
  and asks for `objective_scale`. With `objective_scale = 1e10` the solve and
  every scaled component are multiplied by `omega` and the method reaches
  `x = 1`, `nu = 2e-10`. No automatic objective scaling is included.
- A KKT point is first-order only: a saddle point (`min -x1 x2` on `x1^2 + 4
  x2^2 <= 8` from `(0, 0)`) is returned as `converged`, and the message says
  "first-order conditions only; no second-order condition is checked". LICQ
  failure at a converged point (MI-28: `x = 6e-5`, since `c = x^2` meets the
  tolerance there) is stated in the message and in `diagnostics.licq`.
- A nonconvex equality problem with a zero Lagrangian Hessian at the start
  (`min x1` on the unit circle from `(2, 2)`) converges after 36 accepted steps
  and 401 rejected trials: the first primal shift is `1e-4` and the first
  Newton steps are long. No trust region or scaled convexification is
  included.
- The certificate of infeasibility is a statement about the stored floats; a
  failed search says nothing about feasibility. Nonlinear infeasibility is only
  ever `suspected_infeasible`.
- The scaled residuals contain a floor of one in their divisors (a choice of
  units, EQ-OPT-NLP-001). Problems far from order one need `variable_scale`,
  block `scale`, `"row_norm"` or `objective_scale` (the divisors then use the
  scaled multipliers); the unscaled values are returned next to them.
- SQP, an active-set QP subproblem and adaptive barrier updates are not
  included. The optional SciPy comparison (SLSQP) is lazy, skipped without
  SciPy, and never the oracle.

## Verification evidence

Commands run at the repository root (base b19a6e28) with
`PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_interior_point.py` under Python 3.12.1 and
  `python -m unittest test_interior_point` under the uv-managed 3.11.15 and
  3.13.14 interpreters: 54 tests, all passing (the optional SciPy comparison
  is the one skipped test on 3.11 and 3.13, where SciPy is absent).
- Oracles: exact substitution of the closed forms above into the KKT conditions
  (`Fraction`); an enumeration of all active sets of 20 strictly convex
  quadratic programs (`n = 3`, four inequality rows and one equality row,
  integer data) with exact KKT solves, and of 12 more with two or more active
  rows (the returned multipliers of those are checked by an exact residual at
  the exact point, since three active rows make them non-unique); an exact
  Farkas check of the certificate of MI-27, of the equality pair and of the
  non-dyadic pair (`y` proportional to `(0.3, 0.1)` on the stored floats), and
  the exact feasibility of the nearly parallel system whose compensated vector
  must not certify; a KKT residual recomputed in `Fraction` from the returned
  multipliers for MI-23, MI-24 and MI-25.
- Negative controls (kept out of the commit): 29 mutants of the sources, each
  applied to a copy and each failing at least one test: flipped signs of `nu`
  (in the residual, in the Newton residual, in the reported value), no
  fraction to the boundary, no inertia check, convergence on the barrier
  residual, a missing `Jg' Sigma Jg` term, a wrong sign of `d nu`, domain
  failures not rejected, a certificate that allows a negative `y_in`, no gap
  test, multipliers not mapped back from scaled rows, a Hessian without the
  inequality multipliers, a wrong lower-bound row sign, a wrong equality
  multiplier step, a merit decrease without the slack residual, no merit
  penalty, divisors from the physical multipliers, no gradient-relative bound,
  `omega` missing in the complementarity, in the gradient or in the Hessian, a
  compensated vector that certifies, a merit model clipped at zero, a Hessian
  `ValueError` not guarded, a dual shift always used, a non-descent step line
  searched, supplied row scales ignored and an exact projection without the
  support shrink (the table is in the package notes).
- `ruff check` and `ruff format --check` on the new files; `mypy --strict` on
  `nlp.py` and `interior_point.py`.
- `tests/test_documentation_contract.py`, `tests/test_architecture.py`,
  `tests/test_stability.py`, `tests/test_api_reference.py`,
  `tests/test_math_reference.py` and `tests/test_oracle_registry.py` pass; the
  API reference, the signature snapshot and the math reference were
  regenerated.
