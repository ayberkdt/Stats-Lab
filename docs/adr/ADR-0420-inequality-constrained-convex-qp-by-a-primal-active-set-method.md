# ADR-0420: Inequality-constrained convex QP by a primal active-set method

- Status: Accepted (one new experimental module; no existing function changes)
- Date: 2026-12-04

## Context

Document 05 of the mathematical-infrastructure specification asks, after the
equality-constrained QP of ADR-0386, for stage B: a small dense convex QP with
inequality rows, solved by an active-set method with a phase I (or a documented
feasible start), a blocking-constraint step, release of the most negative
multiplier, deterministic tie-breaking and an anti-cycling rule, with infeasible
and unbounded claims only on checked certificates. Fixture MI-19 was left
unimplemented by ADR-0386.

A search of `src/uncertis` for `active_set`, `inequality` and `solve_convex_qp`
found `numerics/optimize/unconstrained/box_projected.py` (a projected-gradient method for boxes
that is not a QP solver and has its own multiplier convention for bounds) and
`numerics/optimize/convex/equality_qp.py` (`solve_equality_qp`, `KKTResidual`, equality rows only).
`numerics.linalg.analyze_equality_constraints` supplies the rank and inconsistency
analysis of the equality rows. Nothing solved `A_in x <= b_in`.

## Decision

1. **Module.** `uncertis.numerics.optimize.convex.inequality_qp` (registered experimental in
   `MODULE_STABILITY`, exported from `uncertis.numerics.optimize`):
   `solve_convex_qp`, `ConvexQPResult`, `InequalityKKTResidual`,
   `QPInfeasibilityCertificate`, `RecessionCertificate`, `box_constraint_rows`,
   `verify_infeasibility_certificate`, `verify_recession_direction`.
2. **Problem and convention** (EQ-OPT-QP-002, derived here from classical
   Lagrangian conditions). `min 1/2 x'Hx + q'x`, `A_eq x = b_eq`, `A_in x <=
   b_in`, `H` symmetric positive SEMIdefinite (a negative eigenvalue below
   `-1e-10 ||H||` gives status `unsupported`). `L = f +
   lambda'(A_eq x - b_eq) + nu'(A_in x - b_in)`, `nu >= 0`, the convention of
   document 01 and ADR-0386. Bounds are ordinary rows; `box_constraint_rows`
   builds them (lower bounds first, then upper bounds, `None`/infinite entries
   give no row), so the multiplier of a bound is an entry of
   `inequality_multipliers` with the same sign rule.
3. **Row scaling.** Each row is divided by its largest entry (option
   `row_scaling`). With `a_hat = a / s` and `b_hat = b / s` the term
   `nu_hat (a_hat x - b_hat) = (nu_hat / s)(a x - b)`, so `nu = nu_hat / s`;
   likewise `lambda = lambda_hat / s`. The result carries both the residuals of
   the original data (`kkt`) and of the scaled system (`scaled_kkt`) and the
   factors used. A zero row is decided at once: `0 <= b_i` with `b_i < 0` is
   infeasible (certificate `y = e_i`, exact), with `b_i >= 0` it is ignored
   (multiplier zero); a zero equality row with `b_i != 0` is infeasible, with
   `b_i = 0` it is dropped.
4. **Equality rows.** `numerics.linalg.analyze_equality_constraints` on the scaled
   rows: `inconsistent` gives a Farkas vector (checked below), redundant
   consistent rows are dropped (multipliers zero, `multipliers_unique = False`,
   `dropped_equality_rows` lists them).
5. **Phase I.** If the start (`x0`, default zero, first projected on the
   equality rows through `solve_equality_qp` with `H = I`) is infeasible, the
   same loop solves the linear program `min t` subject to `A_in x - t <= b_in`,
   `t >= -1`, `A_eq x = b_eq` from `t_0 = max(A_in x_0 - b_in)`, and stops as
   soon as `t <= 0`. If the optimum has `t > feasibility_tolerance` the problem
   is infeasible. Derivation of the certificate: the Lagrangian of the linear
   program is `t + nu'(A x - t 1 - b) + lambda'(A_eq x - b_eq) + nu_t(-t -
   1)`, so stationarity gives `A_in'nu + A_eq'lambda = 0` and `1 - sum(nu) -
   nu_t = 0`; complementarity gives `nu'b_in = nu'A_in x - t sum(nu)`, hence
   `b_in'nu + b_eq'lambda = -t (1 - nu_t) < 0` for `t > 0` (the bound row is
   inactive then, `nu_t = 0`). So `y = (lambda, nu)` is a Farkas vector.
6. **Main loop** (a primal active-set method, [REF-NOCEDAL-WRIGHT-2006,
   Section 16.5], not read in this work; the steps below are the classical ones
   and are derived here). The working set `W` holds inequality rows with
   linearly independent rows (together with the kept equality rows); it starts
   with the active rows at the start, in index order, keeping independence. Each
   iteration solves `min 1/2 p'Hp + g'p` subject to `A_W p = 0`, `g = Hx + q`:
   `solve_equality_qp` when the reduced Hessian `Z'HZ` (`Z` an orthonormal null
   basis of `A_W`) is positive definite and the returned point passes a check
   against `||g||`; otherwise an eigen-decomposition of `Z'HZ`. In the second
   case a zero-curvature eigenvector `v` with a reduced-gradient component
   `c = v'Z'g != 0` gives the descent ray `d = -c Z v` (`H d = 0`, `g'd < 0`),
   and otherwise the minimum-norm step and least-squares multipliers. With no
   freedom left (`|W| = n`) `p = 0` and the multipliers solve `A_W A_W' mu =
   -A_W g`. A step is cut at `alpha = min_i (b_i - a_i'x) / (a_i'p)` over rows
   outside `W` with `a_i'p > 0`; ties within `1e-12 alpha` (relative) take the lowest
   index; the blocker joins `W`. At a stationary point the multipliers of `W` are
   read: all `nu >= -tolerance` times the gradient scale `max(||g||, ||q||, ||H|| ||x||)` ends the run, otherwise the most
   negative one (ties: lowest index) leaves `W`. A ray with no blocking row is
   an unbounded candidate.
   *Why a released row is not re-added at once:* if `nu_j < 0` at the stationary
   point of `W`, any descent direction `d` with `A_{W \ j} d = 0` has `g'd =
   -mu'A_W d = -nu_j a_j'd < 0`, so `a_j'd < 0`: the move leaves the row.
7. **Anti-cycling.** The state `(x, W)` of a run without progress is
   deterministic, so a repeated working set within a stalled run is a cycle.
   `anti_cycling="bland"` (default) then switches to Bland's rule [REF-BLAND-1977]
   (release the lowest-index negative multiplier, lowest-index blocker), until
   a step of positive length occurs; a second repeat is reported as
   `stagnation` with `stop_reason = "cycling"`. `"bland_always"` uses Bland's
   rule from the first iteration; `"none"` reports the first repeat. Bland's
   rule is cited as classical, not read: its finiteness is a result for the
   SIMPLEX method on linear programs. It is NOT derived here for this active-set
   method, not even for `H = 0`, so no finiteness claim is made for either kind
   of problem; the detector and the iteration limit (default `50 (n + m) + 100`
   per phase) are the guard, and status `max_iterations` is never success.
   Evidence for the switch: Beale's cycling LP (data typed from memory, optimum
   -5/4 checked by enumeration) with `row_scaling=False` makes `anti_cycling=
   "none"` report `stagnation`/`cycling`, while `"bland"` reaches -5/4 with
   `bland_steps > 0` (a test). With the default row scaling the same LP does not
   cycle under any mode, which is why the unscaled test is the one that needs
   the rule; a simulated cycle (a patched subproblem alternating two faces)
   covers the switch bookkeeping as well.
8. **Certificates, exact.** `infeasible_certified` carries `y = (y_eq, y_in)`
   as `Fraction` vectors with `y_in >= 0`, `A_eq'y_eq + A_in'y_in = 0` exactly
   and `b'y < 0` exactly, verified by `verify_infeasibility_certificate` on the
   data as stored (floats converted exactly). A computed float vector is
   projected on the exact null space of its support rows (then of all rows),
   scaled so the largest entry is 1, replaced by its `limit_denominator(1e9)`
   rationalization when that still passes, and checked. Phase I tries this exact
   certificate first, also for a small positive optimum; only an optimum `t`
   above `feasibility_tolerance max(length, ||x||)` without a verified vector is
   `suspected_infeasible` (`length` = the larger of `||q||/||H||`, `||b||`,
   `||x0||`), a smaller one is accepted as feasible within that tolerance. If no
   projection passes the status is `suspected_infeasible` (e.g. rows antiparallel only up to one
   rounding unit: the exact data are feasible far away, `|x| ~ 4.5e15`, see the
   test). `unbounded_certified` carries `d` with `H d = 0`, `A_eq d = 0`, `A_in d
   <= 0`, `q'd < 0` exactly, from the projection of the computed ray on the
   exact null space of `H`, `A_eq` and the rows that vanish along it, checked by
   `verify_recession_direction`; for `H` positive semidefinite `d'Hd = 0`, so
   `f(x + t d) = f(x) + t q'd` from every feasible `x`. A ray that fails the
   check gives `stagnation`, `stop_reason = "suspected_unbounded"` and the
   unverified vector in `unverified_direction`. A ray is a certificate of
   unboundedness only with a FEASIBLE point, so the certificate also carries
   `base_point`: the iterate converted to rationals and projected (exactly) on
   the equality rows and the rows active within the tolerance, accepted only if
   every row of the stored data holds exactly; otherwise the status is
   `stagnation` with `stop_reason = "feasible_point_not_verified"` and `x` is
   `None`. A given `x0` is used as the start only if its inequality rows hold
   exactly (rational check); its equality rows are held to a relative
   tolerance and are otherwise corrected by a least-norm step (three passes and
   a residual check, else `breakdown`). Phase I that stagnates is `stagnation`
   (`phase_one_...`), not a feasibility claim.
9. **Results.** `x`, `equality_multipliers`, `inequality_multipliers`, `active_set`
   (the independent working set), `active_rows` (all rows active within the
   tolerance), `multipliers_unique` (active rows independent), `degenerate`
   (more active rows than unknowns or dependent), `solution_unique`
   (`False` when a direction with `H d = 0` that is zero along the equality and
   all active rows exists; `True` when none exists in the strict-multiplier
   null space; `None` when undecided), `kkt` and `scaled_kkt`
   (`InequalityKKTResidual`: stationarity, equality violation, positive
   inequality violation, dual sign violation, complementarity, each unscaled,
   with its scale, and scaled), counts (`subproblem_solves`, `additions`,
   `releases`, `degenerate_steps`, `bland_steps`) and the event list.
   `status` is from document 01's list: `converged`, `max_iterations`,
   `stagnation`, `breakdown`, `infeasible_certified`, `suspected_infeasible`,
   `unbounded_certified`, `unsupported`. Multipliers below zero by at most the
   tolerance are clipped to zero and the residuals are computed after the clip.
10. **Dual objective.** `dual_objective = L(x, lambda, nu)` equals
    `min_y L(y, lambda, nu)` when the stationarity residual `r` vanishes.
    `dual_lower_bound` is given only for status `converged` with `nu >= 0`:
    for `H` positive definite with smallest eigenvalue `mu`, `L - ||r||^2 / (2
    mu)` (valid because `L(., lambda, nu)` is quadratic with Hessian `H >= mu I`
    and gradient `r` at `x`; the arithmetic is floating point), for a singular
    `H` only when `||r||` is at rounding level, then `L`. Otherwise `nan`.
    `dual_gap = objective - dual_lower_bound`.

## Derivations of the fixtures (closed forms)

- **MI-19.** Projection of `p = (2, 0)` on `a'x <= c`, `a = (1, 1)`: `nu =
  max(0, (a'p - c) / ||a||^2) = (2 - 1) / 2 = 1/2`, `x = p - nu a = (3/2, -1/2)`;
  stationarity `x - p + nu a = (-1/2 + 1/2, -1/2 + 1/2) = 0`. The QP objective
  here is `1/2||x||^2 - 2 x_1 = -7/4`; with the constant `1/2||p||^2 = 2` it is
  `1/4`. For `c = 3`: `nu = 0` (the max), `x = (2, 0)`, objective `-2` (`0`
  with the constant).
- **MI-23.** `(x - 2)^2 = 1/2 (2) x^2 - 4 x + 4`; the unconstrained minimum 2 is
  infeasible, so `x = 1`; `2 (1) - 4 + nu = 0` gives `nu = 2`; the QP objective
  is `-3`, `-3 + 4 = 1`.
- **QP version of MI-27.** Rows `-x <= -1`, `x <= 0`: `y = (1, 1)` has `A'y =
  -1 + 1 = 0`, `b'y = -1 + 0 = -1`. Phase I: `min t` with `-x - t <= -1`,
  `x - t <= 0` has optimum `t = 1/2` at `x = 1/2`, with `nu = (1/2, 1/2)`; the
  normalized certificate is `(1, 1)`, equal to the oracle's. Equalities `x = 1`,
  `x = 2` give `y = (1, -1)` (MI-20).
- **Unbounded PSD case.** `H = diag(0, 1)`, `q = (-1, 0)`, row `-x_2 <= 0`,
  start `x = 0`: `d = (1, 0)` has `H d = 0`, `A_in d = 0 <= 0`, `q'd = -1 < 0`;
  with the extra row `x_1 <= 4` the ray is blocked and `x = (4, 0)`: stationarity
  `H x + q + nu a = (0 - 1 + nu, x_2) = 0` gives `nu = 1`, `x_2 = 0`.
- **Degenerate vertex.** `H = I`, `q = (1, 3)`, rows `x_1 - x_2 <= 0`, `-x_2 <=
  0`, `-x_1 <= 0` (the cone `0 <= x_1 <= x_2`), three rows active at the origin
  in two unknowns. Stationarity `(1, 3) + nu_0 (1, -1) + nu_1 (0, -1) + nu_2
  (-1, 0) = 0` gives `nu_2 = 1 + nu_0`, `nu_1 = 3 - nu_0`: the multipliers are a
  one-parameter family, `nu_0 in [0, 3]` (not unique, LICQ fails). The exact
  enumeration finds two vertex solutions, `nu = (0, 3, 1)` and `(3, 0, 4)`; the
  working set `{0, 1}` of the start has `nu = (-1, 4)` (row 0 negative) and row 0
  is released, then one zero-length step adds row 2 and the multipliers are
  `(0, 3, 1)`.
- **Beale's LP** (classical, not read; data written from memory): `min -3/4 y_1 +
  20 y_2 - 1/2 y_3 + 6 y_4` with `1/4 y_1 - 8 y_2 - y_3 + 9 y_4 <= 0`, `1/2 y_1 -
  12 y_2 - 1/2 y_3 + 3 y_4 <= 0`, `y_3 <= 1`, `y >= 0`. The exact enumeration of
  all 128 subsets of the 7 rows in `Fraction` arithmetic gives the optimal value `-5/4`
  (the test asserts it; the solver reaches it from the origin, where six rows
  are active in four unknowns, with six zero-length steps).
- **Row scaling.** Scaling the MI-19 row by `s` multiplies `a` and `c` by `s`:
  `x` is unchanged and `nu` is `1/(2 s)`; for `s = 1e6` and `1e-6` the test
  checks `nu s = 1/2` and the unscaled residuals.

## Consequences

- `solve_equality_qp` is reused for the positive-definite subproblem. Two
  behaviours of the existing routine found while writing the module are FIXED
  in `src/uncertis/numerics/optimize/convex/equality_qp.py` (minimal changes, all fixtures of
  `tests/test_kkt_equality_qp.py` unchanged): (a) with `method="auto"` it took
  the Schur route whenever a Cholesky factor of `H` existed, also for a
  numerically singular `H` (`H = [[2,-2,0],[-2,4,2],[0,2,2]]` has `l_33 ~ 0`
  in floating point), and with `A = [[0,3,-2],[2,-3,3],[0,0,-2]]`, `b = 0`, `q
  = (0.1, 0.2, 0.3)` returned `x = (-0.054, -0.017, -0.0625)` with equality
  violation 0.24; now the Schur route is used only when the smallest squared
  Cholesky pivot exceeds `sqrt(eps)` times the largest one, otherwise the KKT
  route, which gives `x ~ 0` (an explicit `method="schur"` is unchanged and
  documented as such); (b) its scaled equality residual divided by `||A x||`
  and `||b||`, rounding noise when `b = 0` and `x = 0`, so a correct solution
  was `stagnation` (scaled equality 0.5); the scale now includes the
  unit-consistent length `||q|| / ||H||` times `||A||`. This module checks the
  subproblem result against `||g||` as well and starts from a least-norm
  correction, not from `solve_equality_qp`.
- The method is for small dense problems: every iteration forms `Z'HZ`
  densely and the exact certificate checks use rational arithmetic.
- No finiteness proof is claimed for the anti-cycling rule in this method;
  non-termination is reported, not hidden.
- `dual_lower_bound` for a singular `H` is an approximation, not a bound.
- The checked-certificate statements are about the data as stored (floats are
  exact rationals); rounding of data that were meant to be parallel can make an
  exact certificate impossible (`suspected_infeasible`).
- Not done: an SQP method (the next wave), an interior-point QP, a SciPy/HiGHS
  comparison (not used), warm starts, sparse data, nonconvex `H`.

## Changes after an independent review

- Unboundedness: `unbounded_certified` now requires an exactly feasible base
  point (rational projection, exact check of every stored row) and returns it
  (`x`, `recession_certificate.base_point`); otherwise `stagnation`.
- A given `x0` is accepted only when its inequality rows hold exactly (example:
  `b = 1e6`, violation `2.5e-4`, previously accepted); the start projection no
  longer goes through `solve_equality_qp` (`x0 = (1, 1)` on `x1 + x2 = 0`
  was `breakdown`).
- Tolerances are relative to `||H||`, `||q||` and the length scale, with no
  absolute `max(1, .)` floor (MI-19 scaled by `1e-9`/`1e-12`, `H = 1e-11 I`).
- `solution_unique` comes from the reduced Hessian over the equality and the
  strictly active rows with the solver's relative curvature test; independence
  of rows comes from a rank-revealing QR (not squared singular values), so
  `H = diag(1, 1e-6)` is unique and rows at an angle of `1e-5` are independent.
- Phase-I stagnation is `stagnation`; `max_iterations` must be a positive `int`
  (not `bool`); the certificate verifier checks row widths; the Farkas sign
  flip negates the whole vector; the phase-I acceptance tolerance is relative.
- `qp.py`: Schur route only for well-conditioned Cholesky pivots, and a
  reference length in the equality scale (see Consequences).
- Wording: finiteness of Bland's rule is classical for the simplex method only;
  `dual_lower_bound` for a singular `H` is an approximation; the Nocedal and
  Wright reference is labelled "not read".

## Verification evidence

Commands run at the repository root with `PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_qp_active_set.py tests/test_kkt_equality_qp.py`:
  65 + 47 tests, 12 subtests, OK on Python 3.12; the same modules under
  `python -m unittest` on 3.11.15 and 3.13.14: 112 tests, OK. Of the 15 tests of
  `ReviewFixTests`, 14 fail on the code before the review changes; the Beale
  test with `row_scaling=False` restates behaviour that already held.
- The contract tests (`test_documentation_contract`, `test_architecture`,
  `test_stability`, `test_api_reference`, `test_math_reference`,
  `test_oracle_registry`) pass with the regenerated references.
- `ruff check`, `ruff format --check` on the touched files: clean; `mypy
  --strict` on `qp.py` and `qp_active_set.py`: no issues.
- Oracle: the test enumerates all `2^m` active subsets in `Fraction` arithmetic
  (exact KKT solve per subset, `nu >= 0` and feasibility checked); 120 seeded
  positive definite and 120 positive semidefinite random problems (n = 2 or 3,
  1 to 5 inequality rows, an equality row in 30 %) agree: `x` to `1e-8` (PD), the
  objective to `1e-8`, the KKT conditions with exact residuals of the returned
  floats `<= 1e-7`; problems without a KKT point are reported
  `infeasible_certified` with a Farkas vector that passes a check written in the
  test. The random unbounded family of `ReviewFixTests` (60 problems) is
  certified with an exactly feasible base point.
- Fuzz runs outside the repository (scripts not part of the commit, so not
  reproducible from it): 3000 problems with rows scaled by `1, 1e-6, 1e6, 3`
  gave 6 `suspected_infeasible` (rows parallel only up to rounding) and agreed
  with the enumeration otherwise; 4000 problems with arbitrary `q` gave 2300
  converged, 532 infeasible and 1168 unbounded, all certified exactly. These
  runs were repeated after the review changes with the same counts.
- Negative controls (kept out of the commit): six wrong variants (release test on
  `nu > tol`; release of the most positive multiplier; inequality or equality
  multipliers mapped back with `* s`; returned `nu` negated; Farkas gap sign) each
  make at least one test fail.
