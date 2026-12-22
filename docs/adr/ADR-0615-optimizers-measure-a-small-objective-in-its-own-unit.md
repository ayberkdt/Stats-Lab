# ADR-0615: Optimizers measure a small objective in its own unit

- Status: Accepted
- Date: 2026-12-22
- Closes: ADR-0479 finding C16, ADR-0494 item 8, ADR-0497 item 11

## Context

`minimize_bfgs` stops when `||g|| <= 1e-8`. The test compares a quantity that
has the unit of the objective with a fixed number. `1e-12 f` therefore met it at
any start and was reported as converged where nothing had been minimised.

ADR-0494 named four routines. Seventeen routines were run on the Rosenbrock
function and on a quadratic, each multiplied by factors from `1e-300` to `1e12`.
Thirteen had the fault: BFGS, L-BFGS, SQP, the dense and the sparse
interior-point method, the projected box method, trust-region Newton-CG, the
four Riemannian methods, ISTA and FISTA. Nelder-Mead did not, because its test is
relative.

A second fault gives the same wrong answer. With a difference step far below the
scale of the variables both evaluations round to the same number. The gradient
estimate is zero, its rounding error is large, and the start was accepted
because "zero is within the error".

## Decision

1. At the start the solver measures the size of the objective,
   `S = max(|f|, max_i |g_i| X_i)` [EQ-OPT-UNIT-001]. For `S < 1` it minimises
   `2^k f` with `1 <= 2^k S < 2` and returns every result in the caller's unit.
   For `S >= 1` nothing changes.
2. The rule is the default. It replaces an answer that was wrong, not one that
   was merely different.
3. It is in one module, `numerics.optimize._objective_unit`, and not in each
   solver.
4. A start very close to the minimiser makes `S` tiny, and rounding of `x` can
   then keep the scaled gradient above the tolerance for good. A run that cannot
   lower `f` any more is accepted when the gradient meets the tolerance in the
   caller's unit and the relative gradient `eps^(1/3)` in the scaled one.
5. A step that the caller gives to ISTA or FISTA stays the largest one, because the
   proximal map of a nonconvex penalty exists only below a limit. The default is
   now "one in the unit of the run".
6. For constrained problems the unit is chosen only when the caller left
   `objective_scale` at one. The result reports the factor in
   `objective_scale`.
7. Before a difference gradient below its own rounding error is accepted, the
   displacement grows by factors of eight until `f` changes. If the first change
   is a decrease with a relative slope above `eps^(1/3)`, the run ends without
   convergence and the message asks for a larger `typical_scale`.

### Alternatives

- *A relative test, `||g|| <= tol max(1, |f|)`.* It depends on an additive
  constant in `f` and does nothing for a small `f`.
- *A purely relative test for every size.* It would change every run with a
  large objective, for which no wrong answer was found.
- *A decimal factor.* A power of two is exact, so the iterates of `2^j f` are
  equal bit for bit.

## Consequences

- Runs with an objective of size one or more are unchanged. The others do more
  iterations than before, because before they did none.
- An absolute tolerance chosen for a tiny objective is now read in its unit. A
  caller who set `1e-20` for `1e-12 f` asks for more than before.
- Not covered: the *variables*. For `|x|` near `1e9` the gradient test can still
  be met early, and `initial_scale` or a change of variables is needed.
- Not covered: a small objective on a large constant. `1 + 1e-12 f` has size one,
  and a relative gradient of `1e-12` is accepted. Subtract the constant.
- Not covered: failures that are reported as such for objectives of `1e8` and
  more (ADR-0494 item 9). They are honest but could be fewer.

## Verification

- `tests/test_objective_unit.py`: thirteen routines, factors `1e-300` to `1`,
  distance to the minimiser and equal iterates for powers of two; tiny
  constants; starts next to the minimiser; the difference-step refusal.
- Eight existing tests had pinned the old behaviour. Each was read before it was
  changed.
