# ADR-0422: Implicit differentiation of KKT solution maps with refusals, a re-solve study and a bilevel wrapper

- Status: Accepted (one new experimental module; no existing function changes)
- Date: 2026-12-04

## Context

Fixtures MI-31 to MI-36 ask for derivatives of the solution of an optimization
problem with respect to parameters. The library already differentiates the
root of a residual equation (`numerics.residual_implicit_tangent`,
`residual_implicit_adjoint`, `linear_implicit_*`, ADR-0344): those routes take
an equation `F(u, theta) = 0` and a primal point, certify it by a Newton
correction and refuse a singular `F_u`. They do not know about multipliers,
inequality constraints or active sets, and they have no finite-difference
re-solve study or bilevel wrapper. The symmetric indefinite factorization with
inertia (`numerics.linalg.kkt`, ADR-0384) and the KKT residual conventions
(`numerics.optimize.convex.equality_qp`, ADR-0386) already exist and are reused: `numerics.linalg.kkt` is
imported, nothing in it or in `numerics.optimize` is edited, and `numerics` does not
import `numerics.optimize` (same architecture layer).

## Decision

New module `uncertis.numerics.implicit.kkt` (experimental, exported
from `uncertis.numerics`). It does not bind to an optimizer: the caller
supplies a record `KKTPoint(x, theta, equality_multipliers,
inequality_multipliers)` and a `ParametricKKTProblem` of dense callables
(gradient, Lagrangian Hessian, the mixed derivative of the Lagrangian
gradient, constraint values, Jacobians and their parameter derivatives). An
adapter from `NLPResult` of the interior-point package belongs to integration.

### 1. Tangent and adjoint (EQ-IMPL-KKT-001, -002, derived here)

Convention `L = f + lambda' c + nu' g`, `c = 0`, `g <= 0`, `nu >= 0`. With
`z = (x, lambda, nu_A)` over the strictly active set `A`:
`R(z, theta) = (grad_x L, c, g_A)`. The solution map satisfies
`R(z(theta), theta) = 0`; the chain rule gives `R_z dz + R_theta d = 0`, with

```
K = R_z = [[ grad_xx L  Jc'  JA' ],      R_theta = [ d grad_x L / d theta ]
           [ Jc         0    0   ],                [ c_theta             ]
           [ JA         0    0   ]]                [ g_A,theta           ]
```

`K` is symmetric (the Hessian block is, and the constraint blocks appear once
and transposed). The tangent is `dz = -K^-1 R_theta d`. For an outer goal
`Q(z, theta)` the total derivative is `Q_z' dz/dtheta + Q_theta`, and moving
`K^-1` onto `Q_z` by transposition gives `K' a = Q_z`,
`dQ/dtheta = Q_theta - R_theta' a` (one solve for any number of parameters).
`d grad_x L / d theta` contains the parameter dependence of the constraint
gradients weighted by the multipliers: for `f = x^2/2`, `theta x - 1 = 0` it
is `d/dtheta (x + lambda theta) = lambda`, and a mutant without that term is
caught by the re-solve study. The multipliers of inactive inequalities are
zero in a neighbourhood, so their derivative is zero and they are passed to
the callbacks as exact zeros (a mutant that passes the recorded values fails a
test). The matrix is the original, unregularized one; `regularization` in the
certificate is `0.0`.

### 2. Inertia and second-order evidence (derived here)

For `K = [[H, J'], [J, 0]]` with `J` of full row rank `r`, and an orthonormal
`Q = [Y Z]` with `Z` a basis of the null space of `J`, congruence with
`diag(Q, I)` turns `K` into a matrix whose `(Y, multiplier)` block
`M = [[Y'HY, (JY)'], [JY, 0]]` has `JY` nonsingular and the Schur complement
of `M` in `K` equals `Z'HZ` (the inverse of `M` has a zero upper-left block,
so the coupling terms vanish). `M` is congruent to `[[0, I], [I, 0]]`, so its
inertia is `(r, r, 0)`, and by the additivity of the inertia over a Schur
complement `In(K) = In(Z'HZ) + (r, r, 0)`. Hence `In(K) = (n, r, 0)` exactly
when the reduced Hessian `Z'HZ` is positive definite, the strong second-order
sufficient condition on the active set. The module reports the inertia of
`numerics.linalg.symmetric_indefinite_factorization`, the flag
`second_order_sufficient`, and by default (`require_second_order=True`)
refuses a point that is not a strict local minimizer as `unsupported`; with
`False` the stationary map is differentiated and the flag says `False`.

### 3. Active-set classification (EQ-IMPL-KKT-005, convention)

Row `i` with scaled primal margin `-g_i/p_i` and scaled dual margin
`nu_i/d_i` and a threshold `tau` (default `1e-8`): active if the first is at
most `tau` and the second is above it; inactive in the converse case; weakly
active if both are at most `tau`; violated, negative multiplier or
complementarity broken otherwise (`invalid_structure`; by default the record
test below refuses those first). Default scales are `p_i = max(1, |J_i|_1
max(|x|_inf, 1))`, which assumes a primal point of unit scale (pass
`primal_scales` otherwise), and `d_i = max(|grad f|, |Jc' lambda|, |Jg'
nu|)_inf / |J_i|_inf`, the size of the stationarity terms per unit of the row
gradient, with no unit floor (`1` if those terms vanish), so multiplying the
objective by a constant changes neither the classification nor `dx`; both can
be passed. A weakly active row returns the status `nondifferentiable`: the
solution map may have different one-sided derivatives there (MI-33: 0 and 1;
MI-35 at the switch) or may still be differentiable (`f = (x - theta)^2/2`
with `g = x - theta`), so a classical derivative is not certified and no
value is returned. Without the unit floor a multiplier of `1e-12` that is the
whole stationarity term is strictly active (`theta = -1e-12` in MI-33). The thresholds are conventions, not a theorem: a solver that stops
with a loose tolerance can make a degenerate problem look regular, and the
tests show that the same point is classified or refused depending on `tau`.

### 4. Statuses and refusals

Only statuses of document 01 are used: `converged` (certified derivative),
`nondifferentiable`, `singular`, `breakdown` (a recomputed tangent or adjoint
residual above the tolerance), `nonfinite` (NaN or infinity returned by a
callback, or a non-finite goal passed to `vjp`), `invalid_structure` (wrong
shapes, asymmetric Hessian, a malformed outer value or gradient, an inner
record at another theta, and the classification's own findings when the record
test did not refuse them first) and `unsupported` (the record is not a KKT
point to `kkt_tolerance`: scaled stationarity (where constraint terms give it
a scale), equality and inequality violation, dual sign, complementarity, and
the Newton-correction test below; a violated constraint is refused here by
default; or the point is not a strict minimizer, or its inertia is unreliable,
while `require_second_order` is true). Malformed
arguments raise `SolutionDerivativeInputError`; a numerical refusal is
returned with a reason and `None` in place of every derivative. `K` is solved
once by the symmetric indefinite factorization (with two refinement steps) and
the factors are reused for every direction and every adjoint solve; the
certificate counts factorizations, solves (every solve with the factors,
refinement included) and auxiliary solves (condition estimate and Newton test)
separately. The nonsymmetric route refactors at every solve and counts that.
**Newton-correction test (EQ-IMPL-KKT-007, derived here):** with the factored
`K` the correction `delta = K^-1 R(z, theta)` of the record is computed and
the record is refused (`unsupported`) unless `|delta_x|_inf <= kkt_tolerance
max(|x|_inf, 1e-6)`. A scaled gradient test cannot tell a flat objective
from a converged one (`f = 1e-9 (x^4/4 + x^2/2 - theta x)` at `x = 1.5`
against `x = 1`; `x^4/4 - theta x` at `theta = 0`; MI-34 off by `1e-3`);
the correction is relative to the size of the point, as in EQ-IMPL-CERT-001.
Without constraint terms the Newton test is the stationarity test. An
optional `max_condition` refuses (`singular`) a map whose condition estimate
exceeds it (default none). The tangent and
adjoint residuals are recomputed from independently assembled blocks
(`_block_kkt`), not from the matrix that was factored, and compared with the
tolerance after the scale `|K|_inf |dz|_inf + |R_theta d|_inf` (EQ-IMPL-KKT-003).
The condition number is a lower bound on `cond_1(K)` in exact arithmetic from alternating sign-vector solves with `K` and `K'` (the idea is classical and was not read here; no published method is claimed); it is neither an upper bound nor an error bound. The adjoint residual is scaled by `|K|_1`, the infinity norm of `K'`.
`ImplicitSolutionMap` also handles a general nonsymmetric `K` (pivoted
elimination, explicit transpose for the adjoint) and a dot test
`<w, J d> = <J' w, d>` (EQ-IMPL-KKT-004) between one tangent and one adjoint
solve.

### 5. Re-solve study and bilevel wrapper

`finite_difference_study(solve, theta, direction, reference=...)` re-solves at
`theta +- h d` with `h = s max(1, |theta|_inf) / |d|_inf` over the grid
`s = 1e-1 ... 1e-7`, returns forward, backward and central quotients, the
one-sided gap (a kink indicator), the central error against the caller's
implicit derivative, the best step and the contiguous plateau within a factor
of ten of it, and excludes steps whose re-solve fails a caller `accept` test
or changes a caller `branch` label (the active set). `BilevelObjective`
calls the inner solve afresh at each point, differentiates only a solve that
reports `converged` with status `converged` and whose record passes the KKT
tolerance, propagates any other inner status without calling the outer
gradient, enforces a budget of inner solves (`budget_exhausted`) and counts
inner solves and adjoint solves separately. The opt-in regularized
approximation of the specification, an operator route (matrix-free `K`) and
batched directions beyond reuse of the factors are not implemented.

### 6. The existing residual route and MI-33 (decided, not a defect)

An earlier check reported that `residual_implicit_tangent` returns `du = 1.0`
without refusal for `F = u - theta` at `theta = 0`. This is correct for the
equation it is given: `F` is smooth, `F_u = 1`, the implicit function theorem
gives `u = theta` and `du = 1`. The bound-constrained problem has the solution
map `max(theta, 0)`, which is not the root of `u - theta = 0` for
`theta < 0`; the kink belongs to the complementarity of the inequality
problem, which that residual does not encode. The residual routes certify
a root of an equation, the new module certifies a KKT point; the new module
refuses the same `theta = 0` as `nondifferentiable` because the pair
`(g, nu) = (0, 0)` is weakly active. `implicit_derivatives.py` is not edited,
and a test records both behaviours.

### 7. NaN objective at a finite point (finding, existing routes)

`residual_implicit_tangent` refuses a NaN residual ("residual must be finite")
and validates the supplied Jacobians. The pure automatic-differentiation
routes do not: `gradient(lambda x: nan * x[0], [1.0])` returns `(nan,)`,
`jacobian(lambda x: [nan * x[0]], [1.0])` returns `((nan,),)`,
`jacobian_vector_product`, `value_and_vjp` and `value_and_hvp` return NaN
products with a NaN value. They are not edited here; the new module checks
every callback and every goal passed to `vjp` and returns `nonfinite`.

### 8. Fixture values (hand derivations, checked against exact fractions)

- MI-31 (`f = (x - t)^2/2 + l x^2/2`, `theta = (t, l)`): `H = 1 + l`,
  `R_theta = (-1, x)`, so `dx = -R_theta/H = (1/(1 + l), -x/(1 + l))` and at
  `t = 2`, `l = 1/2`: `x = 4/3`, `dx = (2/3, -8/9)`. With `Q = (x - y)^2/2`
  and `y = 1`: `a = (x - y)/H = 2/9`, gradient `= -R_theta a = (2/9, -8/27)`.
  With `y = theta/2` the explicit term `Q_theta = -(x - y) / 2` adds to the
  `t` component.
- MI-32 (`x1 + x2 = theta`): `K = [[1,0,1],[0,1,1],[1,1,0]]`,
  `R_theta = (0, 0, -1)`, `K dz = (0, 0, 1)` gives `dz = (1/2, 1/2, -1/2)`.
- MI-33 (`g = -x`): `theta > 0` inactive, `K = [1]`, `R_theta = -1`, `dx = 1`;
  `theta < 0` active, `K = [[1,-1],[-1,0]]`, `R_theta = (-1, 0)`, `K dz =
  (1, 0)` gives `dx = 0`, `dnu = -1` (`nu = -theta`); `theta = 0` weakly
  active. Rows scaled by `1e6` or `1e-6` give `dnu` scaled inversely.
- MI-34: `H = 12 (x - theta)^2 = 0` at `x = theta`, so `K = [0]`; the map
  `x = theta` has derivative 1 but the system cannot certify it: `singular`.
- MI-35 (`g = |x|^2 - 1`, `theta = 3/2`): `x = (1, 0)`, `nu = 1/4`,
  `H = (1 + 2 nu) I = 3/2 I`, `JA = (2, 0)`, `R_theta = (-1, 0, 0)`; `K dz =
  (1, 0, 0)` gives `dx = (0, 0)`, `dnu = 1/2`; inertia `(2, 1, 0)`. Inactive
  branch `theta = 1/2`: `dx = (1, 0)`, `dnu = 0`. At `theta = 1`: refused.
- MI-36 (`A = [[2, 2], [1, 3]]`, `theta = 2`): `z = (-1/4, 3/4)`,
  `R_theta = A_theta z = (3/4, 0)`, `dz = (-9/16, 3/16)`; adjoint for
  `w = (1, 1)`: `A' a = w` gives `a = (1/2, 0)`, gradient `-R_theta' a = -3/8 =
  w'dz`; with `A` in place of `A'` the vector is `(1/4, 1/4)`, gradient
  `-3/16`.
- Additional: equality plus bound (`x1 + x2 = theta`, `x1 <= 1`, `theta = 3`):
  `x = (1, 2)`, `lambda = -2`, `nu = 1`, `dz = (0, 1, -1, 1)`; a constraint
  with `g_theta != 0` (`x <= theta` for `min (x - 1)^2/2`): `dx = 1`,
  `dnu = -1`; `theta x = 1`: `dx = -1/4`, `dlambda = 1/4` at `theta = 2`.

## Consequences

- A certified derivative is the derivative of the mathematical local solution
  map under the stated assumptions; it is not the derivative of the iterations
  of a solver and says nothing about global optimality.
- The dense small path is `O((n + m + a)^3)` once per map plus `O((n + m +
  a)^2)` per direction; there is no operator route yet.
- A tolerance-dependent refusal (weak activity at `tau`) is by design:
  callers who want the derivative of a nearly degenerate problem must tighten
  the solver and `tau`, not loosen the refusal.
- Not covered: barrier-solution derivatives, directional derivatives at a
  switch, derivatives through an unrolled optimizer, an `NLPResult` adapter.

## Verification evidence

Commands from the repository root with `PYTHONPATH="src;tests"` (base
b19a6e28).

- `python -m unittest tests.test_solution_derivatives` (69 tests): OK on
  Windows Python 3.12.1, 3.11.15 and 3.13.14. The tests added after review
  (`ReviewRepairTests`) fail on the earlier code where the behaviour changed.
- Negative controls (kept out of the commit): fourteen source mutants were
  applied one at a time. Eleven fail at least one test (tangent right-hand
  side without the minus sign, adjoint gradient with `+ R_theta' a`, weak rows
  treated as active, `dnu` mapped back wrongly, a transpose solve with `K`,
  the negative-multiplier test removed, the record check removed,
  the zero-pivot check removed, the second-order test removed, NaN callbacks
  replaced by zero, the check matrix built from swapped blocks). Two further
  mutants (parameter derivatives of the active constraints dropped; the
  recorded inactive multiplier passed to the callbacks) first survived and
  led to the tests `test_active_constraint_depending_on_theta` and
  `test_inactive_multipliers_reach_the_callbacks_as_exact_zeros`; both now
  fail. The mutant that removes the module's own symmetry test is not
  detected because the factorization of `numerics.linalg.kkt` refuses the same matrix
  first (two layers of one check). The wrong-transpose case is also a test
  with `mock.patch`.
- `ruff check`, `ruff format --check` on the new files and `mypy --strict`
  on `solution_derivatives.py`.
- `tests/test_documentation_contract.py`, `tests/test_architecture.py`,
  `tests/test_stability.py`, `tests/test_api_reference.py`,
  `tests/test_math_reference.py` and `tests/test_oracle_registry.py` pass; the
  API reference and signature snapshot were regenerated.
