# ADR-0497: Guard branches of the numerical core at the edge of the double range

- Status: Accepted
- Date: 2026-12-07

## Context

A branch coverage run of the whole suite left 874 of the 8,282 branches of
`numerics` and `core` unexecuted, 825 of them in 67 files below 95 per
cent. Most are guards: refusals, exits without convergence, shortcuts for
degenerate sizes. Boundary tests were written for them
(`tests/test_assurance_cov_*.py`, 37 files); a branch that no input reaches
got no test and no exclusion mark. Writing a test for a guard means stating
what the routine must do there, and on the inputs below the routine did
something else. Each finding was reproduced on the previous code before
any change and has a test that fails on it. Severity follows ADR-0481: P0
is a wrong answer reported as success, P1 a wrong answer or a false refusal
in ordinary use, P2 a loss of accuracy or a misleading report, P3 a
malformed-input or documentation matter.

1. **Inner product at the edge of the range (P2).** `dense.dot` sums the
   products with `math.fsum`. For finite vectors it raised `OverflowError`
   when a partial sum left the range, also where the sum is a double
   (`(1e154, 1e154, -1e154) . (1e154, 1e154, 1e154)` is `1e308`), raised
   `ValueError` when two products overflowed with opposite signs, and
   returned an infinity when one product overflowed although the inner
   product is representable (`17 * 2**1020 - 15 * 2**1020 = 2**1021`). Its
   docstring names neither exception. `riemannian_trust_region` passed the
   `OverflowError` on for a gradient of `(1e154, 1e154, 1e154)`.
2. **Triangular solves with a component beyond the range (P2).** When one
   component of the solution overflowed, a row with an exactly zero
   coefficient for it still formed `0 * inf = nan`:
   `lu_solve(((1e-310, 0), (0, 1e-310)), (0, 1))` returned `(nan, inf)`,
   and `solve_linear_checked` of the same matrix stopped with
   "condition_estimate must not be NaN" where the one-by-one system
   returns a result. A row with finite products whose partial sum leaves
   the range raised `OverflowError`, and a row with two overflowed
   components of opposite sign and non-zero coefficients raised
   `ValueError` from the summation.
3. **BFGS with an objective of very large scale (P2).** With a difference
   gradient `minimize_bfgs` of `1e170 (x - 1)^2` raised `OverflowError`:
   the rounding error of the gradient was squared. From a scale of about
   `1e154` the slope `g'p` is infinite, and the failure was reported as a
   stalled line search with a predicted decrease of `inf`, with the exact
   gradient too. A rounding error of the difference gradient that is itself
   infinite (`typical_scale=1e-300`) passed the test `||g|| <= r` and the
   start was returned as converged.
4. **Riemannian L-BFGS and a curvature without a reciprocal (P2).** With
   `curvature_threshold=0` a pair whose `<s, y>` is subnormal was stored;
   `1 / <s, y>` is infinite, the two-loop direction is `nan`, and the
   projection raised "z[0] must be finite" before the test that resets the
   memory.
5. **Restoration names the wrong reason (P2).** `restore_feasibility` with
   a `nan` or infinite entry in the Jacobian, or a `nan` residual, ended
   with "the damping grew beyond 1e12"; with an infinite residual it ended
   with "the violation is stationary at a positive value". Neither is what
   happened.
6. **A step that overflows in the constrained and quadratic solvers
   (P2).** For a finite gradient `1e200` and a finite Hessian `1e-250` the
   Newton step is not a double. `minimize_interior_point`, the direct route
   of `minimize_interior_point_sparse`, `solve_equality_qp` on its four
   routes, `solve_convex_qp`, `solve_symmetric_indefinite` and
   `minimize_sqp` raised `ValueError` with messages such as "x[0] must be
   finite", which read as a complaint about an argument. The status
   `"nonfinite"` that the optimizers document for this was never reached,
   because the iterative refinement of the linear solve handed the
   non-finite vector to a validator first.
7. **The same step on the matrix-free route (P2).**
   `minimize_interior_point_sparse(..., route="matrix_free")` raised
   `ValueError` from the operator layer when the preconditioned
   right-hand side overflowed, and when a product overflowed later inside
   the MINRES iteration.
8. **Text and truth values accepted as numbers (P3).** A derivative
   callback of `ProductProvider` or `finite_difference_provider` that
   returned `["1.5"]` or `[True]` was coerced by `float()` and reported as
   `converged` with the values `1.5` and `1.0`. The same objects returned
   without a sequence were already refused.
9. **MINRES-QLP reports an exactly solved system as a breakdown (P1).**
   With a preconditioner the preconditioned norm of a zero residual was
   `nan`. `minres_qlp` of `2 I x = (1, 0)` with an identity preconditioner
   returned the solution `(0.5, 0)` with a true residual of zero,
   `converged=False` and the status `breakdown`; without the
   preconditioner the same call converges.
10. **Docstring of `_magnitude_digits` (P3).** It gave
    `max(0, ceil(log10 |v|)) + 1`; the code computes
    `max(0, floor(log10 |v|) + 1) + 1`, one digit more at exact powers of
    ten.
11. **A difference step far below the scale of the variables (P1).** With
    a difference gradient whose rounding error `r` exceeds the tolerance,
    `minimize_bfgs` accepts `||g|| <= r` and says so in the message. When
    the step is so small that the objective does not change over it, the
    difference gradient is zero and the start is accepted:
    `(x - 1)^2` from `x = 0` with `typical_scale=1e-12` returns
    `converged=True` at `0` with `r = 36.7`. This is the acceptance rule of
    the stopping test, not an overflow.

## Decision

1. **`dot` evaluates the sum again on scaled terms.** When `math.fsum`
   raises, or returns an infinity, each product is formed from the
   mantissas of its factors and its exponent is lowered by a common power
   of two; the scaled terms are summed exactly and the sum is multiplied
   back with ordinary multiplication. A representable inner product is
   returned as the correctly rounded sum of the rounded products, one
   beyond the range as an infinity of its sign. Every input for which the
   first sum is finite returns that sum, bit for bit as before.
2. **A row of a triangular solve never raises on finite input.** When the
   plain sum of the products is not finite or cannot be formed, the row is
   evaluated term by term: a coefficient that is exactly zero contributes
   zero, a component that is an infinity contributes an infinity of the
   sign of its product, terms of both signs give `nan`, and the finite
   terms are summed by `dot`. `solve_lower` and `solve_upper` state this;
   `lu_solve` and the Cholesky solves use them.
3. **BFGS refuses what it cannot represent.** The rounding error of the
   difference gradient is formed by `math.hypot`. An infinite slope ends
   the run with `converged=False` and a message that says the slope is not
   representable. An infinite rounding error of the difference gradient
   ends it with `converged=False` before any gradient test, at the start
   and after an accepted step.
4. **The Riemannian L-BFGS refuses the pair and tests the direction.** A
   pair whose `<s, y>` has no finite reciprocal is skipped whatever the
   threshold. A two-loop direction that is not finite is treated like a
   direction that is not a descent direction: the memory is reset and the
   step is steepest descent.
5. **The restoration says that the values are not finite.** At the entry
   point it ends at once with "the constraint values or the Jacobian are
   not finite". A trial point with such values is rejected like a point
   that cannot be evaluated, and the reason is that sentence when the
   damping runs out on such a trial.
6. **An overflowing step is reported, not raised.** The refinement of the
   interior-point solves stops at a non-finite solution or residual, so
   the existing test of the step is reached and the run ends with
   `"nonfinite"`, the last finite iterate and "the Newton step is not
   finite". `solve_symmetric_indefinite` raises `SolutionOverflowError`, a
   subclass of `ValueError` exported by `numerics.linalg.kkt`.
   `solve_equality_qp` returns the status `"nonfinite"` with the reason
   `"solution_not_finite"` and no `x`; `solve_convex_qp` returns
   `"breakdown"` with the same reason; `minimize_sqp` does not retry such
   a subproblem with shifts and ends with `"nonfinite"`. No solver call is
   wrapped in a handler for `ValueError`: an invalid argument is still
   raised.
7. **The matrix-free route tests the preconditioned right-hand side.**
   When `T rhs` is not finite the solve is not started and the run ends
   with `"nonfinite"`. An overflow that first appears inside the MINRES
   iteration is still refused by the operator layer with `ValueError`; the
   module docstring says so. The operators keep their exception type,
   which other tests fix by name.
8. **An entry of a callback result must be a real number.** `int`,
   `float`, the types registered as `numbers.Real` (numpy scalars,
   `Fraction`) and `Decimal` are converted; a truth value, text or any
   other object gives `"invalid_structure"`, as a wrong length does.
9. **The preconditioned norm of the zero vector is zero.** A form that is
   not positive on a non-zero vector is still `nan`.
10. **The docstring of `_magnitude_digits` states what the code computes.**
    The callers use the count as extra working digits, and the code gives
    the larger count.
11. **The acceptance rule `||g|| <= r` is left as it is.** It belongs to
    the stopping tests of ADR-0494, item 8, which wait for one decision. A
    start at an optimum with a large objective value is accepted by the
    same rule, so refusing every acceptance at the start would turn those
    runs into failures.

## Consequences

- No value changes for input away from the edge of the range. `dot`
  returns the same double wherever its first sum is finite, and the
  triangular solves wherever the sum of a row is finite; 1,129 existing
  tests that use these routines pass unchanged.
- Changed outcomes at the edge. Calls that raised `OverflowError`, or
  `ValueError` with a message about an argument, now return an infinity, a
  `nan` component, a status or a named exception as listed in the
  decisions. Code that caught `ValueError` around
  `solve_symmetric_indefinite` still catches the new exception.
- Changed outcome, to a failure. `minimize_bfgs` with a difference
  gradient whose rounding error is infinite returns `converged=False`
  where it returned `True`; for `1e20 (1 + x^2)` from `x = 1` with
  `typical_scale=1e-300` the earlier acceptance happened to be at the
  minimiser.
- Changed outcome of `solve_linear_checked` for a subnormal diagonal: a
  result with `limit_reached` and no error bound, as for the one-by-one
  system, in place of an exception.
- A new public name, `numerics.linalg.kkt.SolutionOverflowError`.
- Open, item 11. `minimize_bfgs` still reports `converged=True` at the
  start when the difference step is far below the scale of the variables
  and the rounding error of the gradient is finite: for `(x - 1)^2` from
  zero with `typical_scale` of `1e-12`, `1e-30` and `1e-200`, and for
  `1e20 (x - 1)^2` with `1e-12`, `1e-20`, `1e-30`, `1e-100` and `1e-200`
  (with `1e-8` and `1` both converge at one). The message gives the
  resolution; the flag does not.
- Restriction, declared, item 7. On the matrix-free route a Hessian of
  `1e-200` with a gradient of `1e200` still raises `ValueError` ("diagonal
  transpose output must contain only finite values").
- Not changed. `riemannian_trust_region` on the sphere at
  `(1, 1, 1) / sqrt(3)` with a gradient of `(1.5e308, 1.5e308, 1.5e308)`
  raises `ValueError` "u[0] must be finite" from the projection. The type
  is the documented one for a gradient that cannot be used; the message
  does not name the overflow.
- Coverage. With the 37 files the branch coverage of `numerics` and `core`
  is 98.12 per cent (8,126 of 8,282) against 89.45 per cent, measured on
  Linux with Python 3.12 without SciPy as the union of the whole-suite run
  and a run of the new files. For 95 branches of the 67 files the authors
  of the tests gave a reason why no input reaches them or no test was
  constructed; those reasons have not been reviewed by a second person.
- Guards without a test. No input was found that reaches the `nan` of the
  preconditioned norm for an indefinite preconditioner (the cases tried
  are stopped earlier as `preconditioner_breakdown`), the norm test of a
  finite L-BFGS direction, the non-finite refinement candidate of the
  sparse and of the symmetric indefinite solve, the overflow of the
  elastic subproblem of SQP and the preconditioned residual of the
  matrix-free refinement. Mutants of these guards would survive and are
  not listed.

## Verification

"Before" is the code preceding this record. The calls were run against
both trees by one script each. Failed counts include failed subtests.

| Check | Before | After |
|---|---|---|
| `dot((1e154, 1e154, 1e154), (1e154, 1e154, 1e154))` | `OverflowError` | `inf` |
| `dot((1e154, 1e154, -1e154), (1e154, 1e154, 1e154))` | `OverflowError` | `1e308` |
| `dot` of `17 * 2**1020 - 15 * 2**1020`, one product beyond the range | `inf` | `2**1021` |
| `dot` on 400 random vectors of exact products near the top of the range, against rational arithmetic | 4 wrong (after the first repair of `dot`) | all equal |
| `lu_solve(((1e-310, 0), (0, 1e-310)), (0, 1))` | `(nan, inf)` | `(0.0, inf)` |
| `solve_upper` of `((1, 1, 1), (0, 1e-310, 0), (0, 0, 1e-310))`, `b = (0, 1, -1)` | `(nan, nan, -inf)` | `(nan, inf, -inf)` |
| `solve_lower`, row `(1, 1, 1)` after two components of `1.5e308` | `OverflowError` | `-inf` for that component |
| `solve_linear_checked` of the subnormal diagonal | `ValueError`, "condition_estimate must not be NaN" | result, `limit_reached` |
| `minimize_bfgs`, `s (x - 1)^2` from 3, difference gradient, `s = 1e170` and `1e300` | `OverflowError` | `converged=False`, "the slope ... is not representable" |
| The same, `s = 1e158`, and `s = 1e170` with the exact gradient | `converged=False`, "line search could not decrease", predicted decrease `inf` | `converged=False`, "the slope ... is not representable" |
| The same, `s = 1e150` | converged at `1.0` | converged at `1.0` |
| `1e20 (x - 1)^2` from 0, `typical_scale=1e-300` | `converged=True` at `0.0`, resolution `inf` | `converged=False`, "rounding error ... not representable" |
| `riemannian_trust_region`, Euclidean space, gradient `(1e154, 1e154, 1e154)`, constant objective | `OverflowError` | `stagnation`, `radius_collapse` |
| The same with a gradient of `1e100` | `stagnation`, `radius_collapse` | the same |
| `riemannian_lbfgs`, pair with `<s, y> = 1e-310`, `curvature_threshold=0` | `ValueError`, "z[0] must be finite" | runs to its three iterations, three pairs skipped, none stored |
| `restore_feasibility`, `nan` or `inf` in the Jacobian, `nan` residual | "the damping grew beyond 1e12" | "the constraint values or the Jacobian are not finite" |
| The same, `inf` residual | "the violation is stationary at a positive value" | "the constraint values or the Jacobian are not finite" |
| The same, zero Jacobian | "the violation is stationary at a positive value" | the same |
| `minimize_interior_point`, gradient `1e200`, Hessian `1e-250`; gradient `-1e200`, Hessian `1e-200` | `ValueError`, "right_hand_side[0] must be finite" | `nonfinite`, `x = (0.0,)`, "the Newton step is not finite" |
| `minimize_sqp`, exact Hessian, the same two problems | `ValueError`, "x[0] must be finite" | `nonfinite`, `x = (0.0,)`, "the step is not finite" |
| Both, Hessian `1e-100` | `stagnation` | `stagnation` |
| `solve_equality_qp`, `H = 1e-250`, `q = 1e200`, four routes | `ValueError` on each | `nonfinite`, `solution_not_finite`, no `x` |
| The same, `H = 1e-100` | converged, `x = -1e300` | the same |
| `solve_convex_qp`, `H = 1e-250`, `q = 1e200` | `ValueError` | `breakdown`, `solution_not_finite` |
| `minimize_interior_point_sparse`, direct route, Hessian `1e-250` and `1e-200` | `ValueError`, "sparse matvec input must contain only finite values" | `nonfinite`, `x = (0.0,)` |
| The same, matrix-free route, Hessian `1e-250` | `ValueError` | `nonfinite`, `x = (0.0,)` |
| The same, matrix-free route, Hessian `1e-200` | `ValueError` | `ValueError` (item 7, declared) |
| `ProductProvider`, value callback returning `["1.5"]`, `[True]` | `converged`, `(1.5,)` and `(1.0,)` | `invalid_structure` |
| The same returning `[1.5]`, `[2]` | `converged` | `converged` |
| `minres_qlp`, `2 I x = (1, 0)`, identity preconditioner | `(0.5, 0.0)`, `breakdown`, `true_residual_check` | `(0.5, 0.0)`, `converged` |
| The same without a preconditioner | `converged` | `converged` |
| `tests/test_assurance_guard_overflow.py` (19 tests, 717 subtests) | 233 failed | all passed |
| `tests/test_assurance_guard_linalg.py` (28 tests, 53 subtests) | 25 failed | all passed |
| `tests/test_assurance_guard_range_edge.py` (13 tests, 407 subtests) | 13 failed | all passed |
| `tests/test_assurance_guard_constrained.py` (13 tests, 50 subtests), `tests/test_assurance_guard_qp_overflow.py` (12 tests, 50 subtests) | not collected: they import names that this record adds | all passed |
| 25 mutants, one for each guard that a test reaches | | 25 killed |
| 37 files `tests/test_assurance_cov_*.py`, Python 3.12 with SciPy | | 698 passed, 230 subtests |

The second row of `dot` on random vectors refers to the tree in which
`dot` already scaled a sum that could not be formed but returned an
infinite first sum as it was; the four cases have exactly one product
beyond the range.

## References

- [EQ-LINALG-002] and [EQ-LINALG-003] for the triangular solves,
  [EQ-LINALG-KKT-001] for the symmetric indefinite solve.
- [REF-GOLUB-VANLOAN-2013, Sections 1.1 and 3.1] for the inner product
  and the substitutions.
- [REF-NOCEDAL-WRIGHT-2006, Section 8.1] for the rounding error of a
  difference gradient.
- [REF-CHOI-PAIGE-SAUNDERS-2011, Section 7] for the preconditioned norm of
  MINRES-QLP.
- [EQ-OPT-RIEM-012] for the curvature condition of the Riemannian L-BFGS,
  [EQ-OPT-FILTER-002] for the restoration, [EQ-OPT-NLP-002] and
  [EQ-OPT-SQP-001] for the steps of the interior-point and SQP methods.
- ADR-0494, item 8, for the stopping tests that item 11 belongs to;
  ADR-0481 for the severity scale.
