# ADR-0461: Variable scaling inside the iteration and a second-order correction for the interior-point method

- Status: Accepted (two opt-in arguments of `minimize_interior_point`, one result subclass, three report classes; the default route is unchanged)
- Date: 2026-12-05

## Context

Two rows of the mathematical-infrastructure ledger were open for
`minimize_interior_point` (ADR-0421, ADR-0445):

- MR-06-04, scaling inside the solvers: `constraint_scaling="row_norm"`
  rescales the rows, and `NonlinearProblem.variable_scale` scales the
  stationarity test, but "no variable scaling inside the iteration". The
  iteration of the method has absolute thresholds (the initial slack floor
  `1e-2`, the barrier start `mu0 = 0.1`, the shifts `1e-4` and `1e-8` of the
  reduced system, the step test `||dx|| > 1e-12 (1 + ||x||)`), so a problem
  whose variables or bounds differ by many orders of magnitude meets them badly.
  The module `numerics.implicit.scaling` has `VariableScaling` (ADR-0393,
  `x = S z`) with the maps of points, gradients, Hessians and Jacobians.
- MR-06-03, merit function and line search: "no second-order correction in
  `minimize_interior_point`". The l1 merit line search can reject the full step
  near a solution (the Maratos effect); `minimize_sqp` (ADR-0428) has a
  correction, the interior-point method has none.

## Decision

1. **`variable_scaling: VariableScaling | None = None`.** With a scaling `S` the
   iteration runs on the scaled problem and the result is mapped back; with
   `None` (the default) the code path is the one of ADR-0421, unchanged.
   - Scaled problem: objective `f(S z)` with gradient `S grad f` and Hessian
     `S H S`; for each constraint block the value `c(S z)`, the Jacobian `J S`,
     a product `J v` as `J (S v)`, a product `J' w` as `S J' w`, the weighted
     Hessian `S H S`; bounds `l / S`, `u / S`; the declared `scale` and `linear`
     of a block are kept; every variable scale is one. `S` therefore takes the
     place of `NonlinearProblem.variable_scale` in the scaled residuals: the
     scaled stationarity of the scaled problem is `omega s_j |r_j|`, that of the
     original problem with `variable_scale = S` (derived here).
   - Mapping back (derived here): `x = S z`; `lambda`, `nu` of the constraint
     blocks are unchanged by a change of variables; a bound row `z_j <= u_j / s_j`
     has the multiplier `s_j` times that of `x_j <= u_j`, so bound multipliers
     are divided by `s_j`; a bound slack is multiplied by `s_j`;
     `inequality_scales` of the bound rows are divided by `s_j`, which makes
     `nlp_kkt_residual(problem with variable_scale = S, x, ..., result.equality_scales,
     result.inequality_scales)` reproduce `result.kkt`.
   - Residuals: `result.kkt` is the residual of the ORIGINAL problem at `x`;
     `result.variable_scaling` (a `VariableScalingReport`) holds `S`, `z`, the
     residual of the scaled run (the one the iteration decided on) and the
     original one. `converged` needs both within the tolerance; otherwise the
     status is `stagnation` and the message gives the original residual. If the
     original residual cannot be evaluated (a callback raises
     `NLPEvaluationError` at the returned point), a scaled `converged` is
     reported as `stagnation` as well, with the reason in the message, and
     `result.kkt` then falls back to the scaled residual.
   - `result.kkt` is the original problem's residual with `S` replacing the
     problem's own `variable_scale`, so `kkt.max_scaled` is not comparable with
     that of an unscaled run of a problem that carries its own scale; the
     unscaled components (`stationarity`, `equality`, `inequality`,
     `complementarity`) are the true ones.
   - The evaluations that map the result back (the original residual and the
     check of a Farkas vector) are counted neither in `result.counts` nor
     against `max_iterations`.
   - A Farkas vector found in the scaled rows is searched again on the
     original rows (`J S` differs from `J` by rounding, and the exact check is
     on stored floats); the status is `infeasible_certified` only if the new
     vector is exact, else `suspected_infeasible`. An upgraded result carries the
     message of the exact check; one kept as `suspected_infeasible` keeps the
     scaled run's message with a note that the vector is not exact on the
     original rows.
   - Not combined with `globalization="filter"` (a `ValueError`; the filter
     result class carries no scaling report).
2. **`second_order_correction: bool = False`.** In the merit route, when the
   first trial point of an iteration (the full fraction-to-boundary step
   `alpha`) is rejected, one corrected step is computed and tried before the
   backtracking continues (derived here from the rule that is classical for SQP
   and is used in ADR-0428; the sources were not read):
   - The residual of the stacked constraints in slack form is
     `r = (c, g + s)` (scaled rows). The trial point `(x + alpha dx, s + alpha ds)`
     has `r_trial`. The corrected step solves the Newton system of the
     iteration with `r_soc = alpha r + r_trial` in place of `r`, using the SAME
     factorization.
   - Because `ds` and `dnu` were eliminated with `r_g`, the stationarity rows of
     the reduced right-hand side change by `Jg' Sigma (r_g - r_g_soc)`
     (`Sigma = diag(nu / s)`) and the equality rows become `-c_soc`; then
     `ds = -r_g_soc - Jg dx` and `dnu = -((s nu - mu) + nu ds) / s`, new
     fraction-to-boundary steps `alpha_p`, `alpha_d` from these.
   - The corrected point `(x + alpha_p dx2, s + alpha_p ds2)` is accepted if the
     same Armijo test passes: `phi <= phi0 + eta alpha_p D + noise` with the
     slope model `D` of the original step. Otherwise the original step is
     halved as before. One correction per iteration; the correction is counted
     (`attempted`, `accepted`).
   - For an affine row `r_trial = (1 - alpha) r` (because `J dx = -r`), so
     `r_soc = r` and the correction vanishes: only curvature of the constraints
     changes the step.
   - Only with `globalization="merit"` (a `ValueError` otherwise; the filter
     module is not touched).
3. **Result class.** `InteriorPointResult(NLPResult)` with
   `variable_scaling: VariableScalingReport | None` and
   `second_order: SecondOrderStatistics | None`, returned only when one of the
   options is used. Without them the result is the `NLPResult` of before (the
   filter route keeps `FilterNLPResult`). The three classes live in
   `numerics.optimize.constrained.interior_point` and in its `__all__`; no
   package export was added.

## Consequences

Derivations and checks (all in `tests/test_interior_point_scaling_soc.py`):

- Maratos problem `min 2 (x^2 + y^2 - 1) - x` subject to `x^2 + y^2 = 1`
  (solution `(1, 0)`, `lambda = -3/2` from `(3, 0) + lambda (2, 0) = 0`; the
  Lagrangian Hessian `(4 + 2 lambda) I` is `I` there). From `x = (cos t, sin t)`
  with `lambda = -3/2` the Newton step is tangent, `p = -sin t * tau`
  (`grad f . tau = sin t` for `tau = (-sin t, cos t)`), so
  `p = (sin^2 t, -sin t cos t)`. Then `|x + p|^2 = 1 + sin^2 t`, hence
  `c(x + p) = sin^2 t` and `f(x + p) - f(x) = 2 sin^2 t - sin^2 t = sin^2 t`: the
  l1 merit `f + rho |c|` rises by `(1 + rho) sin^2 t` for every `rho >= 0`, so
  the full step is rejected whatever the penalty. The test evaluates the problem
  at the first recorded trial point and checks these values.
- Corrected step (derived here): `c_soc = c(x) + c(x + p) = sin^2 t`;
  `Jc = 2 x'` with `|x| = 1`; `2 x . d = -sin^2 t`, tangential part unchanged, so
  `d = p - (sin^2 t / 2) x`. The second recorded trial point agrees with this
  to `1e-10`, and `|c|` there is below a tenth of that at `x + p`.
- Accepted-step counts, merit route, `t = 0.1, 0.3, 0.8` (commands below): without
  the correction 6, 6, 8 accepted and 5, 5, 7 rejected trials, the first step
  length `0.25`; with it 2, 3, 4 accepted and 1 rejected (the first trial,
  replaced by the corrected point), every step length 1, one correction tried
  and accepted per run. A trial that was evaluated and refused by the merit
  test counts as rejected even when the corrected point replaces it, so
  `rejected_steps` equals the corrections accepted in these runs. In the inequality form
  `1 - x^2 - y^2 <= 0` (`nu = 3/2`; the correction acts on the slack rows) the
  starts `t = 0.3` and `0.8` need 7 and 9 accepted and 4 and 7 rejected steps
  without it and 5 and 6 accepted, 2 and 2 rejected (the two corrected steps
  per run) with it. The ledger sentence "the accepted
  step count changes as the source predicts" holds for these starts; it is not a
  statement about other problems. The solution and `lambda = -3/2` agree with
  the exact values to `1e-7` and `1e-6`.
- Variable scaling, box problem `min (1/2) ((x1 - 3a/2)/a)^2 + (1/2) ((x2 + b/2)/b)^2`
  on `0 <= x1 <= a`, `0 <= x2 <= b`: the solution is the corner `(a, 0)` with
  `nu_up[0] = 1/(2a)` and `nu_lo[1] = 1/(2b)`. For `a = 1e6`, `b = 1e-6` and no
  `variable_scale` in the problem, the default run converges in 47 accepted and
  103 rejected steps (22 and 49 for `a = 1e3`, `b = 1e-3`; 42 and 75 for
  `a = 1e-6`, `b = 1e6`) and the scaled run in 6 and 0 in every case, both at the
  exact solution (relative error at most `6.2e-9`). The recovered multipliers
  match `1/(2a)` and `1/(2b)` to a relative `1.5e-8`.
- A finding that narrows the claim: the method is nearly affine invariant, so
  the same problem with `variable_scale = (a, b)` in the problem and no option
  also needs 6 steps, and on an ellipsoid problem with variables of size `1e12`
  against `1e-12` the default run needs 6 steps as well. The option
  matters where the absolute thresholds meet a bound, a slack or a shift, and it
  carries the scale into the iteration instead of the test only; it is not a
  general speed-up.
- Constraint blocks given by a Jacobian, by `jvp` and `vjp`, an equality block
  declared linear and an inequality block give the exact solution and the same
  constraint multipliers (`1/sqrt(2)` for the ellipsoid
  `min -(x1/a + x2/b)` on `(x1/a)^2 + (x2/b)^2 <= 1`, `lambda = -1` for
  `min (x1/a)^2 + (x2/b)^2` on `x1/a + x2/b = 1`) with and without the option.
- Default path: 122 calls of `minimize_interior_point` made by the 54 existing
  tests of `tests/test_interior_point.py` compared field by field (status, point,
  value, counts, multipliers, slacks, message, history, residual) on the base
  tree and on this tree: identical. With `second_order_correction=True` the 54
  tests pass; with a scaling of `(1/2, 1, 2)` in every call 52 pass and the two
  that differ test a scale-dependent quantity (the size of a recorded primal
  shift and the value `1e6` of a `row_norm` row scale).
- Limits: no convergence theorem is claimed for the correction in the slack form
  or for the combination with damping of the dual step; one correction per
  iteration (no repeated corrections); the correction is not available with the
  filter route; a scaling is not available with the filter route; the sparse and
  matrix-free routes have neither option; the module text and the equation
  registry entry of EQ-OPT-NLP-002 say that the DEFAULT merit route has no
  correction (the entry now names the option and the filter route's
  restoration phase).

## Verification evidence

Commands run at the repository root (base 25052f56):

- `python -m pytest tests/test_interior_point_scaling_soc.py`: 23 passed (Python
  3.12), also with `python -m unittest` under Python 3.11; with the
  documentation-contract, math-reference, architecture and `test_interior_point`
  modules: 94 passed.
- `python -m pytest tests/test_interior_point.py tests/test_filter_line_search.py
  tests/test_interior_point_sparse.py tests/test_sqp.py`: 158 passed.
- A comparison script that runs the 54 tests of `tests/test_interior_point.py`
  on an extracted copy of the base tree and on this tree and compares every
  recorded result: 122 of 122 identical.
- `ruff check`, `ruff format --check` (ruff below 0.17) on the two touched
  files, `mypy src/uncertis`: clean.
- Negative controls (kept out of the commit; each fails at least one test of the
  new module): the sign of the shift `Jg' Sigma (r_g - r_g_soc)`, `c_soc = r_trial`
  without `alpha r`, the same for the slack row, the corrected point taken with
  `dx2` instead of `alpha_p dx2`, the bound multiplier not divided by `s_j`, the
  Jacobian scaled by `1/s_j` instead of `s_j`, the bound slack not mapped back,
  the residual of the scaled run returned as `kkt`, and `x` not mapped back.

References: [EQ-NUM-SCALE-001], [EQ-OPT-NLP-002], [EQ-OPT-FILTER-001],
[REF-NOCEDAL-WRIGHT-2006]. The second-order correction against the Maratos
effect and the l1 merit function are classical and were not read for this work;
the formulas above are derived here.
