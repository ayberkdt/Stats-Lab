# ADR-0616: A convex QP is finished in rational arithmetic when rounding decides

- Status: Accepted
- Date: 2026-12-22
- Closes: ADR-0479 finding C02

## Context

`solve_convex_qp` accepted a residual below the rounding of the largest
component of `x`. Next to a variable of `1e12`, a variable of size one could end
away from its bound with every accepted residual small. On 4,000 seeded problems
with 3 to 20 decades of data 160 answers with the status `converged` were wrong
in a component.

The floor could not simply be removed. The active-set iteration works in the
same arithmetic, so it chooses the wrong working set and then stops honestly
without an answer. That is better than a wrong answer and is still a failure on
a problem with an exact solution.

## Decision

1. Residuals are measured row by row. No rounding allowance is left.
2. When the point that ends the run fails that test, or rounding makes a blocking
   row depend on the working set, the active-set method is continued from its
   working set in `fractions.Fraction` arithmetic, for at most
   40 unknowns plus working rows. In exact arithmetic the sizes do not matter.
3. A larger problem that fails ends as `stagnation` with the reason
   `residual_above_tolerance`.
4. The rational linear algebra is in one module, `numerics.linalg._rational`.
   The dense interior-point method had its own null space and its own
   elimination for the Farkas vector. Both are replaced by the exact projection
   that the QP uses.

The systems are solved by fraction-free elimination on integers. The step solves
for the minimiser of the face and not for the step from `x`, because the
fractions of `x` are long.

## Consequences

- The same 4,000 problems: 4,000 converged, none wrong, in the same time.
- The refinement of a problem with 40 unknowns takes about two seconds from a
  warm start, one with 20 less than a tenth. It runs only where the answer was
  wrong before.
- Above 40 a badly scaled problem is refused and not solved. Scaling it is the
  caller's task.

## Verification

- `tests/test_exact_active_set.py`: 600 coupled problems against an enumeration
  of all working sets in rational arithmetic that shares no code with the
  solver; hand-solved cases for a bound, an infeasible start, a singular Hessian,
  a linear program, and the four ways to have no answer.
- `tests/test_assurance_convex_qp_scale.py`: 750 box problems against the closed
  form. The allowance that the test had made for the largest component is gone.
