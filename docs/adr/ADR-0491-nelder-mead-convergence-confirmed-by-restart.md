# ADR-0491: Nelder-Mead convergence confirmed by a restart

- Status: Accepted
- Date: 2026-12-07

## Context

ADR-0483 stored high-precision minimisers for four test problems and
compared every optimizer with them. The comparison found one result that
the routine reported as converged and that was wrong. Severity follows
ADR-0481: P1 is a wrong result reported as valid.

1. **`minimize_nelder_mead` reported convergence in a valley that has no
   minimiser (P1).** On Beale's function `f(x, y) = (1.5 - x + x y)^2 +
   (2.25 - x + x y^2)^2 + (2.625 - x + x y^3)^2` (minimum 0 at `(3, 0.5)`)
   from the start `(-2, 3)` the call returned `converged=True` with the
   message "simplex tolerance met" at `x = -1649647.18`, `y = 1.0000006`,
   where `f = 0.4520098534665243`, after 9597 evaluations and 5220
   iterations. The best point had moved `1649645.18` from the start. The
   valley is `y = 1 + c / x` with `x -> -infinity`: the three residuals tend
   to `1.5 + c`, `2.25 + 2 c` and `2.625 + 3 c`, so along it `f` tends to
   its infimum over `c`, `14.203125 - 13.875^2 / 14 = 0.45201`, which is not
   attained. At termination the value spread was `2.2e-12` against the
   tolerance `1e-10` and the point spread `9.75` against `sqrt(1e-10)` times
   `max(1, |x|) = 16.5`; both tests pass because the simplex is small
   relative to its distance from the origin. The value stops changing while
   the point keeps moving, so a test on the objective alone cannot see it.
   An earlier repair already made the routine refuse convergence on `f(x) =
   x`, where the simplex runs off to infinity; this valley does not leave
   the range of that test.

## Decision

1. **A claimed convergence is confirmed by restarting.** When the simplex
   test is met (value spread at most `tolerance max(1, |f|)` and simplex
   size at most `sqrt(tolerance) max(1, |x|)`, as before), the routine does
   not return. It builds a fresh axis-aligned simplex around the best
   point, with the rule of the first simplex (vertex `i` moves coordinate
   `i` by `initial_step max(1, |x_i|)`), and runs the iteration again.
   When that run also meets the simplex test, its result is compared with
   the previous one:

   - the values must agree, `|f_new - f_old| <= tolerance max(1, |f_old|)`;
   - the points must agree,
     `max_i |x_new,i - x_old,i| / max(|x_new,i|, |x_old,i|, max(1, |x0_i|))
     <= sqrt(tolerance)`.

   If both hold, the result is `converged=True` with the lower of the two
   points and the message "simplex tolerance met, confirmed by k restarts".
   If not, the new result becomes the claim and the routine restarts again,
   at most three restarts in all. After the third, the result is
   `converged=False` with the best of the last two points and a message
   that names what differed: when the values agree and the points do not,
   that the objective is flat along a direction and the minimiser is not
   determined, with the relative displacement; otherwise the change of the
   objective and of the point.
2. **The restarts share the budget.** Every evaluation counts against
   `max_evaluations` and the iteration counts of the runs are added. If
   the budget ends while a restart is running, the result is
   `converged=False` with the best point seen and a message that the limit
   was reached while a restart was confirming the tolerance. A diverging
   simplex ends the run as before.
3. **Nothing is special-cased and no derivative is used.** The decision
   rests on the objective values and points of the runs only. The
   tolerance rule of the first run is unchanged; the accuracy of a
   confirmed result is still the accuracy of the simplex test, of the order
   of `sqrt(tolerance)` (`1e-5`) relative.

## Consequences

- Changed results: `minimize_nelder_mead` on Beale from `(-2, 3)` returns
  `converged=False` (message: "simplex tolerance met but not confirmed: a
  restart changed the objective by 6.05e-08 and the point by 0.0745
  (relative) (after 3 restarts)") at `x = -2050085.76`,
  `f = 0.4520096730215568`, after 10662 evaluations. Every other run that
  converged before and is confirmed returns the same point or a nearby one
  of the same accuracy, with a message that ends in "confirmed by k
  restarts".
- Cost, measured on the 12 stored runs (evaluations before and after):
  Rosenbrock 218 to 286, 126 to 194 and 250 to 318 (68 more each);
  Beale near starts 93 to 159 and 82 to 147; convex six-variable function
  619 to 888, 457 to 979 and 461 to 731; condition-1e8 quadratic 298 to
  958. A confirmed run costs one extra run per restart, so the growth is
  about the cost of re-converging a simplex of the same size: 65 to 68
  evaluations in two variables, 269 to 522 in six variables.
  The documented example in `docs/prerequisites/optimization.md` changes
  from 218 to 286 evaluations accordingly.
- A result that was converged and is not any more: the condition-1e8
  quadratic from `(1, -1)` returned `converged=True` after 258 evaluations
  with a relative error of `4.20e-5`; it now exhausts the budget (20001
  evaluations) while confirming and returns `converged=False` with a
  relative error of `2.47e-5`. The run from `(100, -50)` already
  exhausted the budget before and still does (20003 evaluations,
  `converged=False`). The default budget of 20000 evaluations does not
  suffice on this function once the restart asks for confirmation; whether
  a larger budget would confirm it was not measured.
- A caller that read `converged` from `minimize_nelder_mead` (about a
  dozen call sites in the package, among them multistart,
  sample-average, Gaussian-process fitting and the penalized-smoothing and
  mixed-model fits) now sees `False` in the two cases above, and up to
  `3.2 x` the evaluations of an unconfirmed run in the worst confirmed
  case measured (298 to 958). Those call sites were not individually
  re-checked here for how they use the flag.
- Not changed: `f(x) = x` ends with "simplex diverged" after 112
  evaluations as before. `f(x, y) = x^2`, a line of minimisers, is
  converged at `x = -2.7e-166` after 2297 evaluations (1168 before) from
  `(1, 1.55)`; the objective does not depend on the second coordinate, the
  minimiser is not unique, and the confirmation passed because the restart
  returned the same value and a point within the point tolerance. A valley
  whose value still changes by more than the tolerance between restarts, or
  where three restarts cannot show the drift, can still be reported as
  converged: the confirmation can refute and cannot prove. The accuracy of
  a converged result is still limited to about `sqrt(tolerance)`: the
  largest relative error among the converged runs measured is `1.02e-5`
  after the change and was `4.20e-5` before it (the run that is no longer
  converged).

## Verification

References are the closed-form minimisers stored in
`tests/data/optimization_oracles.json` (ADR-0483), compared as the largest
component error relative to `max(1, |reference|)`; and the closed form of
the valley infimum. "Before" is the tree before this change.

| Check | Before | After |
|---|---|---|
| Beale from `(-2, 3)` | `converged=True`, `f = 0.4520`, 9597 evaluations, error `5.50e+05` | `converged=False`, `f = 0.4520`, 10662 evaluations, error `6.83e+05` |
| Beale from `(1, 1)` and `(2, 0)` | converged, 93 and 82 evaluations, errors `9.57e-07`, `7.37e-07` | converged, 159 and 147 evaluations, same errors |
| Rosenbrock from `(-1.2, 1)`, `(0, 0)`, `(-5, 5)` | converged, 218, 126 and 250 evaluations | converged, 286, 194 and 318 evaluations; errors `2.77e-06`, `4.69e-06`, `1.80e-06` |
| Quadratic, condition `1e8`, from `(0, 0)` | converged, 298 evaluations, error `9.43e-06` | converged, 958 evaluations (3 restarts), error `1.02e-05` |
| Same, from `(1, -1)` | converged, 258 evaluations, error `4.20e-05` | `converged=False`, 20001 evaluations, error `2.47e-05` |
| Same, from `(100, -50)` | `converged=False`, 20003 evaluations | unchanged |
| Six-variable convex function, three starts | converged, 619, 457 and 461 evaluations | converged, 888, 979 and 731 evaluations; errors `1.79e-06`, `2.10e-06`, `4.10e-06` |
| `f(x, y) = x^2` | converged, 1168 evaluations | converged, 2297 evaluations |
| `f(x) = x` | diverged, 112 evaluations | unchanged |
| `tests/test_assurance_nelder_mead.py` | 3 failed, 7 passed | 10 passed |
| `tests/test_optimization_reference_parity.py` (stored-value comparison; the Beale entry removed from the known shortfalls) | 1 failed, 5 passed | 6 passed (7 with the negative control added since, ADR-0483) |

## References

- [REF-NELDER-MEAD-1965] and [EQ-OPT-NM-001] for the simplex iteration and
  its reflection, expansion, contraction and shrink steps; the registry
  entry now states the confirmation rule.
- [REF-NOCEDAL-WRIGHT-2006, Section 9.5] for Nelder-Mead and its lack of
  a general convergence guarantee.
- ADR-0483 for the stored reference values and the comparison that found
  the defect; ADR-0481 for the severity scale.
