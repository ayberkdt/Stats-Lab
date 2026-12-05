# ADR-0387: Limited-memory BFGS and a projected-gradient box method

- Status: Accepted (two new experimental modules; no existing function changes)
- Date: 2026-12-04

## Context

`numerics.optimize.minimize_bfgs` keeps a dense `n x n` inverse Hessian
(`quasi_newton.py`, `identity(size)` and the rank-two updates), so it cannot
serve the matrix-free scale of fixture MI-17 (`n = 10^5`). A search of
`src/` and `tests/` for `lbfgs`, `l_bfgs`, `projected_gradient`, `active set`
and `projected newton` found no limited-memory method and no projection-based
box method in `numerics/optimize/`. Box constraints exist only as the smooth
`BoxTransform` of `minimize_bfgs`, in which a minimum on a bound is a
stationary point in the transformed coordinate and gives no KKT evidence;
`project_box` (`proximal.py`) is a bare projection. The strong-Wolfe search
`quasi_newton._strong_wolfe` exists and is imported unchanged.

## Decision

1. `numerics/optimize/unconstrained/lbfgs.py`: `minimize_lbfgs(function, gradient, x0, *, memory=10,
   gradient_tolerance=1e-8, max_iterations=500, max_function_evaluations=None,
   curvature="skip")` returning `LBFGSResult`, a subclass of
   `OptimizationResult` (so one result hierarchy) that adds `gradient`,
   `stop_reason`, `status`, separate function and gradient counts, history size
   and the counts of skipped and damped pairs. `two_loop_direction` exposes the
   recursion (EQ-OPT-LBFGS-001, classical, not read; checked here against a dense
   BFGS matrix in exact fractions). The scaling is `gamma = s'y / y'y` of the
   newest pair (EQ-OPT-BFGS-002). The first step is steepest descent of length at
   most 1. The history is cleared and the search retried along steepest descent
   once if the line search fails or the direction is not a descent direction.
   The gradient is required (no finite differences). Storage is `O(n m)`.
2. Curvature safeguard (EQ-OPT-LBFGS-002). A pair is kept when `s'y > 1e-10
   ||s|| ||y||`. Otherwise `curvature="skip"` drops it (counted) and
   `"damp"` replaces `y` by `theta y + (1 - theta) s / gamma` with `theta = 0.8
   s'Bs / (s'Bs - s'y)` and `B = I / gamma`; derived here: `s'(theta y +
   (1 - theta) B s) = theta s'y + (1 - theta) s'Bs = 0.2 s'Bs > 0`. Using the
   scaled identity in place of the current limited-memory matrix is a
   simplification of this module. The repair needs `s'Bs - s'y > 0` and `theta`
   in `[0, 1]`; for a tiny positive `s'y` with a large `gamma` it does not, and
   the pair is skipped and counted. Damping is applied only to pairs that fail the
   plain test; a first variant that damped every pair with `s'y < 0.2 s'Bs`
   changed good pairs and needed 556 instead of 37 iterations on Rosenbrock, so
   it was dropped. With the strong-Wolfe search a failing pair did not occur in
   any run tried; the two policies are exercised by substituting an
   Armijo-only search in the tests.
3. Statuses. `converged` only for `||g||_2 <= gradient_tolerance`. Other stops:
   `max_iterations`, `budget_exhausted` (objective evaluation budget; the last
   accepted point is returned with its own value and gradient, never a stale
   one) and `stagnation` (line search finds no decrease; reason `line_search`,
   or `resolution` when the estimated decrease `0.5 g'Hg` of the quasi-Newton
   model, taken before the history is cleared (`0.5 ||g||^2` on the first
   iteration), is below `16 eps |f|`). `resolution` is a heuristic label that
   the search may be limited by rounding, not an established fact; the
   estimate is unchanged by a scaling of `f` (checked at `1e-3`, `1`, `1e3`).
   Unlike `minimize_bfgs`, neither stop is reported as converged.
4. `numerics/optimize/unconstrained/box_projected.py`: `minimize_box_projected`, a
   projected-gradient method with an active/free partition, labelled in its
   docstring as not L-BFGS-B. Each iteration: (a) a projected Cauchy step, an
   Armijo backtracking along `t -> P(x - t g)`; (b) at the Cauchy point, the
   coordinates on a bound whose descent direction points out of the box are
   active, the others free, and a limited-memory direction restricted to the free
   coordinates (pairs restricted to those coordinates, dropped when their
   restricted curvature fails the test) is followed along the projected path with
   Armijo backtracking. If the Cauchy search fails, it is retried once from the
   default step with the history cleared before `backtracking` is declared; the
   accepted Cauchy point is committed before the subspace step, so a budget stop
   in the subspace step returns it. The start must be inside the box (it is not silently
   projected) and every objective evaluation is at a feasible point. `memory=0`
   gives a free-coordinate steepest descent. The result `BoxResult` extends
   `OptimizationResult`; its `gradient_norm` is `||G_1(x)||`, and it carries a
   `BoxKKTReport`.
5. `projected_gradient_residual` (`G_t(x) = (x - P(x - t g)) / t`) and
   `box_kkt_report` (EQ-OPT-BOX-002, derived here). With
   `L = f - lambda'(x - l) - mu'(u - x)` the conditions are `g = lambda - mu`,
   `g_i = 0` free, `g_i >= 0` at a lower bound, `g_i <= 0` at an upper bound; a
   fixed coordinate `l_i = u_i` has no condition and `G_t` is zero there. The
   report returns signed multipliers, the three violations and `satisfied`.
   `converged` for the solver means `||G_1|| <= tolerance`, with `G_1` evaluated
   componentwise without the cancelling subtraction (`(x_i - l_i)/t`,
   `(x_i - u_i)/t` or `g_i` by branch); the literal difference returned 0 for a
   gradient `5e-8` on a coordinate `1e9`. `G_t = 0` iff KKT holds in exact
   arithmetic only. The report is computed with bounds within the tolerance
   counted as active, and `converged` implies `kkt.satisfied` (tested).
6. All new names are experimental (`numerics.optimize.unconstrained.lbfgs`,
   `numerics.optimize.unconstrained.box_projected` in `MODULE_STABILITY`) and exported from
   `uncertis.numerics.optimize`.

## Consequences

- Memory and cost per iteration are `O(n m)`; MI-17 at `n = 4000` peaks at about
  2.3 MB of traced allocations (the dense matrix would need 128 MB), and the
  `n = 10^5` case runs in the slow tier (`UNCERTIS_SLOW=1`).
- The absolute gradient tolerance cannot be met below the rounding of `f`:
  with `f` of order `10^3` and `n = 10^4` a request of `1e-6` ended with status
  `stagnation`; the tests therefore use `1e-4` to `1e-6` where `|f|` is large.
  `minimize_bfgs` reports a stop of this kind as converged by its own rule;
  here it is reported as stagnation.
- Not covered: L-BFGS-B proper (generalized Cauchy point, compact
  representation), general inequality or linear constraints, finite-difference
  gradients, a trust-region variant, noisy objectives (no Wolfe guarantee is
  claimed), second-order evidence of a local minimum (a stationary point is not
  certified as a minimum).

## Verification evidence

Commands run at the repository root (base 63c6e0a5), with
`PYTHONPATH="src;tests"`:

- `python -m pytest tests/test_lbfgs_box.py -q -p no:cacheprovider`: 34 passed,
  1 skipped (the `n = 10^5` slow-tier case). With `UNCERTIS_SLOW=1` and `-k
  hundred_thousand`: 1 passed in 177 s (machine under load).
- Python 3.11.15: `python -m unittest test_lbfgs_box`: 35 tests, OK, 1 skipped.
- MI-12 (`diag(1,10,100)`, `b=(1,2,3)`): `x* = (1, 0.2, 0.03)`, `f* = -0.745 =
  -b'D^-1 b / 2`; L-BFGS (memory 5) 12 iterations, 17 objective and 13 gradient
  evaluations; `minimize_bfgs` (same tolerance `1e-8`) 12 iterations, 32 evaluations
  in total (objective plus gradient).
- MI-13 (box `[0,1]^2`, `f = ||x - (2,-1)||^2 / 2`): `x* = (1, 0)`, `g = (-1, 1)`,
  upper multiplier 1 on coordinate 0, lower multiplier 1 on coordinate 1,
  `G_t = 0` for `t` in `{1e-3, 0.5, 1, 7}`; the point `(0, 1)` is rejected with
  sign violation 2.
- MI-16: Rosenbrock from `(-1.2, 1)`: L-BFGS 37 iterations, 49 + 41
  evaluations; `minimize_bfgs` 40 iterations, 99 evaluations in total. Extended
  Rosenbrock (20 unknowns): 38 against 37 iterations, 54 + 45 against 99.
  Ill-scaled quadratic `(1, 1e2, 1e4)`: 12 against 21 iterations, 19 + 18
  against 52. Rosenbrock with `x1 <= 0.5` (box method): `(0.5, 0.25)`, value
  0.25, upper multiplier 1, 17 iterations, 65 + 35 evaluations. The counts come
  from a script run outside the tests (the tests assert convergence, not counts).
- Box problems against exact enumeration of the `3^4` active-set patterns in
  fractions: eight seeded random convex four-variable cases, all within `1e-5`
  of the exact optimum, KKT report satisfied, every evaluated point inside the
  box.
- Negative controls (mutants run outside the commit, each fails at least one
  test): second loop of the recursion not reversed (MI-12 test), `gamma = 1`
  (default-scale test), residual not divided by `t` (closed-form residual
  test), no projection in the box method (constrained Rosenbrock test), KKT
  signs flipped (sign test), wrong damping curvature (damping test).
- `ruff check`, `ruff format --check` on the two modules, `__init__` imports and
  the test file; `mypy --strict` on the two modules: clean.
