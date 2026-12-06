# ADR-0492: Rows near the start of a quadratic program, and a stated rounding error of an objective

- Status: Accepted
- Date: 2026-12-07

## Context

ADR-0479 made two acceptance tests stricter. Three results that the old
tests let through were then reported as failures, and the test suite showed
them: one on every platform, two on Linux only. Each was reproduced before
any change. In all three the stricter test was right about what it saw; the
causes were elsewhere.

1. **`solve_convex_qp` assumed a row active that was only near the start
   (P1).** The initial working set took every inequality row whose slack at
   the start was within the feasibility tolerance times the largest
   right-hand side. A row in the working set keeps the slack it entered
   with, so such a row kept a slack of up to that band to the end. On the
   quadratic model of the elastic-bar benchmark at its interior-point
   solution (a bound `4e-10` from the start, other right-hand sides of
   order one) the returned step was wrong by `8e-11` to `6e-10` in four of
   ten subproblems, on steps of size `2e-10` to `9e-10`, against the exact
   solution in rational arithmetic. Before ADR-0479 these were reported as
   `converged`; since then as `stagnation`, which was the truthful report
   of a wrong point, and a benchmark test that expects `converged` failed.
2. **A Gaussian-process fit that cannot be certified by the gradient
   (P2, Linux).** On the regularized fit of a 12-point design, all three
   optimizer starts end at the same optimum (values equal to `2e-9`), but
   BFGS takes a last step below the step tolerance with a relative gradient
   of `1e-5` to `5e-5`. ADR-0479 no longer accepts that as convergence, and
   the fit reported `converged=False`. At the stopping point the objective
   changes by `2e-9` to `1e-8` between arguments one unit in the last place
   apart, while the decrease still available is about `6e-12`: the point is
   stationary to the resolution of the objective, and the optimizer has no
   way to know that resolution. On Windows the same fit happens to reach
   the gradient tolerance.
3. **A guide example quoted more digits than the method resolves (P3,
   Linux).** The constrained Bayesian optimization example in
   `docs/foundations/experimental-design.md` showed the best point as
   `0.1425`. The last two evaluations are `0.14264` and `0.14254`, on
   either side of the minimiser `0.142590`, with values equal to `3e-10`;
   which one is reported depends on the rounding of the surrogate fits, and
   Linux reports the other one.

The generated API reference was also one entry behind the code.

## Decision

1. **Initial working set.** A row is taken into the working set at the
   start when its slack is zero to the rounding of its own terms,
   `0 <= slack <= 8 eps max(|b_i|, sum_j |a_ij x_j|)`, or when it is
   violated within the feasibility band (the violation the tolerance
   accepted; unchanged). A row with a larger positive slack is not assumed
   active. If it is active at the solution, a step reaches it, and a step
   stops on a row exactly. The acceptance test of ADR-0479 is not changed.
2. **`minimize_bfgs(objective_noise=...)`.** A caller may state an absolute
   rounding error of the objective, as a number or as a function of the
   point and its value. It changes no iterate and costs no evaluation. It
   is read only at the two exits that cannot take a further step: a step
   below the step tolerance with a relative gradient above `eps^(1/3)`, and
   a line search that finds no decrease. The run is then `converged=True`
   when the decrease `-g'p/2` that the quasi-Newton model predicted for the
   step is at most the stated error, and the message gives both numbers.
   The model must have received a curvature update, so a run on an
   objective that is unbounded below is still refused whatever is stated.
   Without the argument nothing changes.
3. **The regularized Gaussian-process fit states its rounding noise**, the
   estimate `max(1e-9 max(1, |f|), kappa eps (n + |f|))` that restart
   selection already used. The unregularized fit does not: without the
   bounds and the nugget floor the condition number is unbounded, the
   estimate can exceed the range of the objective, and accepting on it
   would certify nothing.
4. **The guide shows the digits the budget resolves** (`0.143` and
   `-0.9863`) and says why.

## Consequences

- `solve_convex_qp` results change when the start lies inside the old band
  of a row without lying on it: the row is reached by a step, the point is
  the solution to rounding, and the event log has one more addition. A
  start on a row (to rounding) and a start outside the band are unchanged.
  On the seeded separable problems of ADR-0479 the counts of converged
  runs are the same as before (148, 143 and 139 of 150 at six, nine and
  thirteen decades).
- The error that remains in a component is the rounding of the largest
  scale of the problem, as ADR-0479 states: with right-hand sides of order
  one, a bound of `4e-10` is met to about `1e-16`, not to sixteen digits of
  `4e-10`.
- New keyword argument `objective_noise` of `minimize_bfgs` (last, default
  `None`). A negative or non-finite statement is a `ValueError`.
- A stated error is not checked. One that is too large accepts points that
  are not stationary; the docstring says so. The estimate used by the
  Gaussian-process fit is an upper estimate (`1.7e-6` in the case above,
  where the measured noise is `1e-8`); the predicted decreases there were
  `3e-12` to `2e-11`, below both.
- `GaussianProcessRegression.converged` of a regularized fit can be `True`
  where it was `False` since ADR-0479; fitted values do not change unless
  restart selection now prefers a different start.
- Not changed: a start that violates a row within the feasibility band
  keeps that violation, and is reported as `stagnation` when the row's own
  terms are small; the unregularized fit; other callers of `minimize_bfgs`
  with noisy objectives.

## Verification

Each row was measured on the code before this record (the merge that
brought in ADR-0479) and after it.

| Check | Before | After |
|---|---|---|
| Elastic-bar quadratic models, ten subproblems, against the exact rational solution | four `stagnation`, largest error `6.2e-10` on a step of `9.4e-10` | all `converged` or certified infeasible as before; largest error `6.8e-15` |
| `tests/test_assurance_convex_qp_scale.py`, class `RowJustInsideTheStart` | 8 subtests fail | 3 tests pass |
| `tests/test_case_b2_elastic_bar.py` | 1 failed | passes |
| Seven test files that use the quadratic program | | 226 passed, 2 skipped, before the new tests were added |
| Regularized fit of the 12-point design, Linux, three starts | `converged=False`; relative gradients `3.5e-5`, `4.7e-5`, `1.1e-5` | `converged=True`; predicted decreases `6.6e-12`, `1.9e-11`, `3.3e-12` against a stated error of `1.7e-6` |
| `tests/test_assurance_objective_noise.py` | the argument does not exist | 7 passed, 24 subtests |
| `minimize_bfgs` on `x`, `-x^2` and `x + 2y` with a stated error of `1e300` | not converged | not converged |
| Guide example, Windows and Linux | `0.14254` and `0.14264` against a quoted `0.1425` | both within the quoted `0.143` |

## References

- [REF-NOCEDAL-WRIGHT-2006, Section 16.5] for the primal active-set method
  and its working set; [REF-NOCEDAL-WRIGHT-2006, Section 8.1] for the
  effect of rounding in the objective on what an optimizer can resolve.
- [REF-DENNIS-SCHNABEL-1996, Section 7.2] for the step and gradient tests.
- [REF-GOLUB-VANLOAN-2013, Section 2.6] for the condition-number estimate
  of the rounding noise.
- ADR-0479, whose acceptance tests these changes leave as they are.
