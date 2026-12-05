# ADR-0429: Adapter from a nonlinear-program result to the solution map, with batched directions

- Status: Accepted (one new experimental module; no existing function changes)
- Date: 2026-12-05

## Context

`numerics.kkt_solution_map` (ADR-0422) differentiates a KKT point that the
caller describes with dense callbacks (`ParametricKKTProblem`) and a record
(`KKTPoint`); it leaves "an adapter from `NLPResult`" to integration. The
nonlinear-program model and solver (`numerics.optimize.NonlinearProblem`,
`minimize_interior_point`, `NLPResult`, ADR-0421) carry bounds as separate
vectors, bound multipliers apart from the user rows, row scales and a scaled
KKT convention, none of which the solution map knows. This record adds the
adapter, the refusal gates of document 07 (step 1), batched directions with
factor reuse and a re-solve check (step 3).

The architecture test puts `numerics` in layer 0 and `numerics.optimize` in layer 1,
so the new module (in `numerics`, as assigned) cannot import `numerics.optimize`.
It reads the problem and the result through structural protocols
(`NLPProblemLike`, `NLPBlockLike`, `NLPResultLike`: read-only properties); a
`NonlinearProblem` and an `NLPResult` satisfy them, and so does any other
object with those attributes. The few things the adapter needs from
`CountedProblem` (stacking the bounds as rows, a dense Jacobian from
`jacobian`, `jvp` or `vjp`, the scaled KKT residual) are written again in the
module and checked against the optimization package in the tests, instead of
imported.

## Decision

New module `uncertis.numerics.implicit.nlp_adapter` (experimental, exported
from `uncertis.numerics`).

### 1. The parameter (EQ-IMPL-NLP-001, derived here)

`ParametricNLP(build, parameter_size, gradient_theta, equality_theta=None,
inequality_theta=None, equality_mixed=None, inequality_mixed=None)`. With `n`
variables, `m` equality rows, `q` user inequality rows and `p` parameters, all
callbacks take `x` and `theta` as tuples:

| callback | signature | shape |
|---|---|---|
| `build` | `theta -> problem` | problem at `theta` |
| `gradient_theta` | `(x, theta)` | `n x p`, `d (grad_x f) / d theta` |
| `equality_theta` | `(x, theta)` | `m x p`, `d c / d theta` (`None`: zero) |
| `inequality_theta` | `(x, theta)` | `q x p`, `d g / d theta` (`None`: zero) |
| `equality_mixed` | `(x, w, theta)`, `w` length `m` | `n x p`, `d (Jc' w) / d theta` at fixed `w` (`None`: zero) |
| `inequality_mixed` | `(x, w, theta)`, `w` length `q` | `n x p`, `d (Jg' w) / d theta` (`None`: zero) |

The bounds do not depend on `theta`. The block passed to the solution map is
`d (grad_x L) / d theta = gradient_theta + equality_mixed(x, lambda) +
inequality_mixed(x, nu_user)` (product rule on `grad f + Jc' lambda + Jg' nu`;
the bound rows have constant Jacobians). A callback that is `None` declares a
zero block; a wrong declaration is caught by `check_parameter_derivatives`
(central differences of the rebuilt problem for each block and for the
assembled Lagrangian derivative) and by `resolve_check`.

Stacked rows follow `CountedProblem`: `[g; x_j - u_j (finite u_j); l_j - x_j
(finite l_j)]` with multipliers `[nu; nu_up; nu_lo]`. Derivatives are returned
in the NLP layout (`dx`, `dlambda`, `dnu` of the user rows, `dnu_lo`, `dnu_up`
of length `n`), and goals of `vjp` are given in it (`NLPGoal`).

### 2. Gates (EQ-IMPL-NLP-002, conventions)

In this order, the first that fails refuses; every refusal has a status of the
common list and a `reason_code`:

1. `not_converged`: solver status other than `converged` is propagated; a
   status `converged` with `converged = False` is `invalid_structure`.
2. `nonfinite_result` (status `nonfinite`): NaN or infinity in the result.
3. `no_exact_hessian` (`unsupported`): the Lagrangian Hessian is never
   approximated.
4. `multiplier_sign` (`invalid_structure`): scaled `omega nu / t` below
   `-sign_tolerance` (default `1e-8`).
5. `nonfinite_products` (`nonfinite`): a callback value is not finite or a
   callback raises `ValueError` or `ArithmeticError`.
6. `kkt_residual` (`unsupported`): the scaled KKT residual recomputed from
   fresh evaluations (the components of `numerics.optimize.constrained.nlp`, with the row
   scales stored in the result) exceeds `kkt_threshold` (default `1e-6`). The
   solver's own record is reported next to it, not trusted.
7. `weakly_active` (`nondifferentiable`): scaled primal margin `-g t` at most
   `tau` and scaled dual margin `omega nu / t` at most `tau` (one threshold
   `margin_tolerance`, default `1e-6`, for both margins: the solution map
   classifies with a single tolerance and its dual-sign and complementarity
   fields share the scales, so separate thresholds would not be honoured; a
   review found that the effective rule was `max(tau_p, tau_d)` on both when
   two were accepted); also the unresolved case in which both margins are above their
   thresholds while the KKT product is within the threshold (observed: an
   interior-point result for `min (x - p)^2`, `x <= 1`, at `p = 1` stops at
   `x = 1 - 2.2e-6`, `nu = 4.3e-6`).
8. `map_<status>`: `kkt_solution_map` refused (singular `K`, second-order
   condition, breakdown, ...); `nonfinite` from it is `nonfinite_products`.

The solution map receives scales that make its margins the adapter's
(`primal_scale = 1/t`, `dual_scale = t/omega`), the classification tolerance
`tau` and the record as it is (inactive multipliers included; an earlier
version passed zeros for inactive rows, which is not needed since the fix of
section 6 and would change the stationarity residual of the record by
`nu_i J_i`). The thresholds are conventions of units, not a theorem, and must
be at least the solver accuracy.

Input handling: each side of the bounds is normalised on its own (`None`
means no bound on that side; a wrong length raises
`SolutionDerivativeInputError`); `equality_scales` and `inequality_scales` of
the result must be empty (the problem's scales are used) or of the right
length, otherwise `SolutionDerivativeInputError`, as `nlp_kkt_residual`
raises `ValueError`.

### 3. Batched directions (EQ-IMPL-NLP-003, derived here)

`jvp_many(directions)` and `vjp_many(goals)` call `jvp` and `vjp` of the one map
built by `nlp_solution_map`; the factorization of `K` is made once at build
(`AdapterCounts.factorizations == 1`) and the batch result reports the
factorizations (0) and solves of that call. A solve count includes the
refinement steps of the map; evaluations of the problem callbacks
(`AdapterCounts.evaluations`: gradient, constraint, Jacobian, product, Hessian
and parameter callbacks, all spent at build) do not change with the number of
directions. `primal_jacobian(route)` assembles `dx/dtheta` by `p` tangents
(columns) or `n` adjoints (rows); a transposition error in either route
disagrees with the other and with the exact solve.

### 4. Re-solve check

`resolve_check(map, parametric, theta, solve, cold_start, direction)` runs
`finite_difference_study` with the implicit `dx` as reference. Every solve,
the base one included, is `solve(problem, cold_start)` with the same start; a
re-solve that is not converged, or whose active-set label (strict, weak and
unresolved rows) differs from the base one, is excluded and
`branch_consistent` says so. Status: `converged` (best accepted central
difference within the tolerance), `breakdown` (it is not), `unsupported` (no
accepted row) or the status of a refused map (no solve is made).

### 5. Fixture values (hand derivations, checked in `Fraction`)

- `min (x - p)^2`, `x <= 1`: `p < 1`: `x = p`, `K = [2]`, `R_p = -2`,
  `dx/dp = 1`. `p > 1`: `x = 1`, `nu = 2 (p - 1)`, `K = [[2, 1], [1, 0]]`,
  `R_p = (-2, 0)`, `dz = (0, 2)`: `dx/dp = 0`, `dnu/dp = 2`. `p = 1`: weakly
  active, refused.
- MI-25 with the objective `(x - a)^2 + (y - b)^2`, `theta = (a, b)`, constraint
  `x^2 + y^2 <= 1`: the solution for `r = |theta| > 1` is `z = theta / r`,
  `nu = r - 1` (stationarity `2 (z - theta) + 2 nu z = 0` gives `nu = r - 1`
  since `z - theta = -(r - 1) z`). Differentiating `z = theta / r`:
  `dz/dtheta = (I - z z') / r`, `dnu/dtheta = z'` (from `d r = z' d theta`). At
  `(2, 0)`: `dx/da = dx/db = dy/da = 0`, `dy/db = 1/2`, `dnu/da = 1`,
  `dnu/db = 0`. At `(3, 4)`: `r = 5`, `z = (3/5, 4/5)`,
  `dz/dtheta = [[16, -12], [-12, 9]] / 125`, `dnu = (3/5, 4/5)`. The test solves
  the linearized KKT system in `Fraction` and compares it with both.
- Equality quadratic `min x'Qx/2 + (q + B theta)'x`, `A x = r + C theta`: `K =
  [[Q, A'], [A, 0]]` is constant, `K dz = (-B d, C d)`; the test uses a 3-variable,
  2-row instance with integer data and `theta = (1/2, -1)`, exact `Fraction`
  solve.
- `min |x|^2/2`, `theta x1 + x2 = 1` (Jacobian depends on `theta`): `lambda =
  -1/(1 + theta^2)`, `x = (theta, 1)/(1 + theta^2)`, `dx/dtheta = (1 - theta^2,
  -2 theta)/(1 + theta^2)^2`, `dlambda/dtheta = 2 theta/(1 + theta^2)^2`; at
  `theta = 2`: `x = (2/5, 1/5)`, `dx = (-3/25, -4/25)`, `dlambda = 4/25`. A
  mutant without `equality_mixed` fails.
- Bounds `0 <= x <= 1`, `min (x - p)^2`: `p = 3`: `nu_up = 2 (p - 1) = 4`,
  `dnu_up/dp = 2`; `p = -1`: `nu_lo = -2 p = 2`, `dnu_lo/dp = -2`; interior:
  `dx/dp = 1`.

### 6. Fix in `kkt_solution_map` (existing function, defect found by review)

The relative stationarity ratio `|r|_inf / max(|terms|, |grad|)` is now
evaluated only if that scale exceeds `1e-8` (a private constant); below it the
field is `None`, as without constraint terms, and the Newton-correction test
(EQ-IMPL-KKT-007) decides whether the record is a solution. A ratio of two
quantities at the level of rounding noise is not a test. The change is one
condition and one comment; scale invariance is kept through the Newton test
(an objective multiplied by `1e-9` is decided by it). `tests/test_solution_derivatives.py`
(its 69 earlier tests) and `tests/test_math_infra_contracts.py` pass
unchanged, and a new regression test reproduces the reviewer's case (equality multiplier `1e-13` and
`2e-9`); with the floor set to zero it fails.

## Consequences

- A derivative is the derivative of the local solution map under the
  assumptions of ADR-0422, not of the solver iterations; a solver that stops
  loosely is refused or differentiated to that accuracy.
- Row scales and `omega` of the result decide the margin units; a solver
  result without scales is read with the problem's own.
- A parameter in the bounds is not supported. There is no operator route;
  `K` is dense.
- Findings: (a) the relative stationarity test of `kkt_solution_map` refused a
  record whose gradient and constraint terms are both at the level of
  rounding noise: a tiny inactive inequality multiplier (`min (x - p)^2`,
  `x <= 1`, `p = 0.4`, multiplier `1.7e-12`, scaled stationarity `8.7e-6`) and
  also a tiny equality multiplier of a regular point (`lambda = 2 (p - 0.4)`
  at `p = 0.4` and `0.4 + 1e-9`); fixed in section 6; (b) an interior-point
  result at a weakly active point need not have a margin below `1e-8`.

## Verification evidence

Commands at the repository root (base 9c55d815), `PYTHONPATH="src;tests"`.

- `python -m unittest tests.test_nlp_solution_adapter` (28 tests): OK.
- Mutants of the module applied one at a time (kept out of the commit), each
  fails at least one test: the jvp assembly of `primal_jacobian` without the
  transpose; `equality_mixed` dropped; the upper/lower order of the stacked
  rows swapped; `unstack` with lower and upper swapped; the sign gate removed;
  the weak gate removed; zero inequality weights in the Hessian; the
  `inequality` part of a goal ignored; the KKT gate removed. The weak-gate and
  goal mutants first survived and led to the exactly weakly active record test
  and the goal tests.
- `ruff check`, `ruff format --check`, `mypy --strict` on the new files;
  `tests/test_documentation_contract.py`, `tests/test_architecture.py`,
  `tests/test_stability.py`, `tests/test_api_reference.py`,
  `tests/test_math_reference.py`, `tests/test_oracle_registry.py`.
