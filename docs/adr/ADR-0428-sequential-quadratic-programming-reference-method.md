# ADR-0428: Sequential quadratic programming reference method

- Status: Accepted (one new experimental module; no existing function changes)
- Date: 2026-12-05

## Context

ADR-0421 added the nonlinear-program model (`NonlinearProblem`, one sign
convention `L = f + lambda'c + nu'g`, `nu >= 0`) and a primal-dual
interior-point method, and said that sequential quadratic programming needed
the inequality QP of ADR-0420 (`solve_convex_qp`). Both now exist. Document 06
of the specification asks for an SQP method with a damped BFGS (or exact,
convexified) Hessian, an l1 merit function with an adaptive penalty, an elastic
subproblem when the linearization is inconsistent, a second-order correction as
a follow-up, rejection of invalid trials, and termination on the KKT residual
rather than on a small step.

Reused without change: `numerics.optimize.constrained.nlp` (problem, `CountedProblem`,
`nlp_kkt_residual` data, `NLPKKTResidual`, `NLPDiagnostics`,
`InfeasibilityCertificate`), `numerics.optimize.convex.inequality_qp.solve_convex_qp` (the
subproblem), and from `numerics.optimize.constrained.interior_point` the evaluation helpers, the
exact Farkas search of linear constraints and the active-set diagnostics.

## Decision

1. **Method** (`uncertis.numerics.optimize.constrained.sqp.minimize_sqp`, EQ-OPT-SQP-001): at
   each iterate solve `min grad f'p + 1/2 p'Bp` subject to `c + Jc p = 0`,
   `g + Jg p <= 0` (bounds stacked as rows, as in `CountedProblem`); the QP
   multipliers are the new multiplier estimates, moved by the step length
   (`(1 - a) old + a qp`). The sign convention is that of `nlp.py`; the QP
   solver uses the same one, so no conversion exists.
2. **Hessian** (EQ-OPT-SQP-002): `hessian="bfgs"` (default) is a Powell-damped
   BFGS approximation of the Hessian of the Lagrangian with
   `y = grad_x L(x_+, lambda_+, nu_+) - grad_x L(x, lambda_+, nu_+)` (same
   multipliers); in exact arithmetic the damping keeps the matrix positive
   definite (`s'r >= 0.2 s'Bs`), and in floating point a guard tests positive
   definiteness after each update and resets a failing matrix to a scaled
   identity (`bfgs_guard_resets` counts the resets); the first update rescales
   the identity. `hessian="exact"` uses
   `NonlinearProblem.lagrangian_hessian` (constraint curvature included) and
   refuses (`unsupported`) a problem without all Hessian callbacks; when the
   matrix has an eigenvalue below `-1e-9` of its size it adds `tau I` with
   `tau = -lambda_min + 1e-3 max(1, ||W||_max)`; the shift is recorded per
   iteration, in `hessian_shifts`, `max_hessian_shift` and the message of a
   converged run ("CONVEXIFIED ... not the exact one"). Shifts added only to
   recover an unbounded or failed elastic QP (BFGS runs, or a positive
   semidefinite exact Hessian) are NOT convexification: they are recorded
   separately (`qp_regularization_shifts`, `SQPRecord.qp_shift`). The criterion is
   positive semidefiniteness of the whole matrix because the QP solver needs
   it; it is conservative (a matrix that is positive definite on the null space
   of the active rows is also shifted).
3. **Globalization** (EQ-OPT-SQP-003): l1 merit function
   `phi = f + rho (||c||_1 + ||[g]_+||_1)` (unscaled, bound rows included),
   slope model `D = grad f'p - rho (theta - theta_lin)` (an upper bound of the
   directional derivative), Armijo constant `1e-4`, halving, at most 40 trials.
   The penalty only increases: above `1.1` times the largest QP multiplier and
   until `q <= 0.9 rho (theta - theta_lin)`; every increase is in
   `penalty_history`. A slope above rounding level is not line searched; a
   failed line search resets a BFGS matrix to the identity once, then
   `stagnation`. A trial that raises a domain error or is not finite is rejected
   like a failed merit test and the last valid state is kept.
4. **Elastic subproblem.** When the QP status is `infeasible_certified` or
   `suspected_infeasible` the iteration solves the elastic QP in `(p, u, v, w)`
   with penalty `max(rho, elastic_penalty)` (always feasible; bounded when the
   Hessian is positive definite, but unbounded when it is singular and a
   direction of zero curvature has a negative slope with all rows satisfied,
   e.g. `min x` s.t. `x^2 - 1 = 0` from `x = 0` with an exact Hessian; the
   iteration then retries with increasing recorded shifts; its
   multipliers saturate at that penalty, so the multiplier rule of the penalty
   is not applied to it). Elastic iterations and runs are reported
   (`elastic_iterations`, `elastic_phases`, the record flag and penalty). A
   QP-infeasible linearization is NEVER a statement about the nonlinear
   problem: `infeasible_certified` comes only from the exact Farkas vector of
   `interior_point._linear_certificate` (constraints declared `linear`), and a
   positive stationary violation without a certificate is
   `suspected_infeasible`.
5. **Second-order correction** (default on, `second_order_correction=False`
   turns it off): when the full step is rejected by the merit test, one more QP
   with the constraint data of `x + p` is solved (`Jc d = Jc p - c(x + p)`,
   `Jg d <= Jg p - g(x + p)`, Jacobians at `x`) and `x + d` is tried with the
   same Armijo test and the same slope. Attempts and acceptances are counted.
6. **Termination.** Only the KKT residual of the returned point, recomputed
   from fresh evaluations (`NLPKKTResidual`): `kkt_residual="unscaled"` (default,
   `max_unscaled`) or `"scaled"` (`max_scaled`). A zero step with unchanged
   multipliers is `stagnation`. A QP that fails after three Hessian shifts is
   `breakdown`. Statuses are those of document 01.
7. **Result class.** `SQPResult` extends `OptimizationResult` and carries the
   same KKT record, diagnostics, certificate and scale fields as `NLPResult`,
   but not its barrier fields (slacks, barrier residual and parameter, dual
   resets, barrier history), which have no meaning here, so `NLPResult` was not
   reused. It adds: the history of `SQPRecord` (accepted and rejected
   iterations with QP status and iteration count, elastic flag and penalty,
   Hessian shift, damping, step norm and length, trials, correction), QP solve
   and iteration counts and the table of QP statuses, elastic phases, correction
   counts, Hessian shifts, BFGS updates, damped and skipped updates and resets,
   the last matrix of the subproblem, and the penalty history.
8. **Registration.** `numerics.optimize.constrained.sqp` is registered experimental; `minimize_sqp`,
   `SQPResult`, `SQPRecord` are exported from `uncertis.numerics.optimize`
   (no existing exported name is reused).

Derivations (all checked by tests):

- Slope model: from `c(x + a p) = (1 - a) c + a (c + Jc p) + o(a)` and the
  convexity of `|.|` and `[.]_+`, `phi(x + a p) <= phi(x) + a D + o(a)` with
  `D = grad f'p - rho (theta - theta_lin)`. With the penalty rule
  `rho (theta - theta_lin) >= q / 0.9`, `q = grad f'p + 1/2 p'Bp`, one gets
  `D <= -1/2 p'Bp` (for `q > 0`: `D < (0.05 - 0.5) p'Bp / 0.9`).
- Damping: `theta = 0.8 s'Bs / (s'Bs - s'y)` gives
  `s'r = s'Bs + theta (s'y - s'Bs) = 0.2 s'Bs`.
- Maratos problem `min 2 (x^2 + y^2 - 1) - x` subject to `x^2 + y^2 = 1`:
  solution `(1, 0)`, `(3, 0) + lambda (2, 0) = 0`, `lambda = -3/2`.
- Inconsistent linearization: `min (x - 2)^2` with `x^2 - 1 = 0` at `x = 0` has
  `Jc = 0`, `c = -1`; the nonlinear problem has the feasible points `+-1`,
  `f(1) = 1 < f(-1) = 9`, `2 (x - 2) + 2 lambda x = 0` at `x = 1` gives
  `lambda = 1`.
- MI-25: along a step `y = (2 + 2 nu_+) s`, so `B` tends to `4` in the explored
  direction; the unexplored direction keeps its initial curvature (a BFGS
  matrix is not the Hessian in directions it has not seen).

Fixture values are those of ADR-0421 (MI-23 to MI-30, same expected values,
tested through both Hessian options), an inconsistent-linearization case, a
nonconvex Lagrangian Hessian case (`min -x^2` on `[-1, 2]`: `x = 2`,
`nu_up = 4`; MI-26 with exact Hessians has `2 + 2 lambda < 0`), the Maratos
problem and the hyperbola `x y = 1`.

## Consequences

- Reference scope: dense, small, local. A nonconvex problem gives a first-order
  KKT point; no second-order condition is checked and no global statement is
  made. No convergence theorem is claimed for the combination of damping,
  elastic mode and correction as coded.
- Measured behaviour (commands below): MI-23, MI-24, MI-29, MI-30 converge in
  one to two accepted steps; MI-25 in 6 to 7; MI-26 in 5 to 6 (1 from the roots, measured for starts -3 to 3 and both options); MI-28 in 14 (the
  returned `x` is `6.1e-5`: `c = x^2 = 3.7e-9` meets the tolerance, LICQ fails
  and the message says so). Agreement with `minimize_interior_point`: solution
  and multipliers within `5e-8` (measured maximum `1.1e-8`) on MI-23, 24, 25,
  29 and on five random QPs; the interior-point method is the less accurate of
  the two (its distance from the exact solution is `1.3e-9` on MI-23 and
  MI-25 and `5.0e-9` on MI-29, against `<= 1e-15` for SQP).
  The seeded hyperbola starts (8 starts of one seeded stream, both options) all converge. The
  inconsistent-linearization case uses one elastic iteration and then 1 more
  accepted step; the elastic penalty is `10`.
- The Maratos problem from the unit-circle points at angles `0.3` and `0.8`
  needs, with the correction off, 8 and 9 accepted steps and 5 and 5 rejected
  trials with BFGS (7 and 9 accepted, 5 and 8 rejected with exact Hessians);
  with it on, 3 and 5 accepted and 1 and 1 rejected (4 and 7 accepted, 1 and 5
  rejected). The correction helps in the cases tested; this is not a general
  statement.
- The penalty never decreases: a large multiplier early in a run raises it for
  the rest of the run. Elastic mode with a penalty that is too small can make
  slow progress toward feasibility; the penalty rule then raises it.
- The exact-Hessian option shifts a matrix that is positive definite on the
  null space of the active rows too (conservative); on the hyperbola the largest
  shift is `0` to `3.1` over the eight seeded starts (`random.Random(1)`,
  uniform in `[-6, 6]^2`), `23` from `(0.1, 0.1)` and `8.2e3` from `(-6, 6)`
  and `(6, -6)`, where the exact-Hessian run ends in `stagnation` (recorded,
  not investigated).
- The BFGS option needs no Hessian callbacks; it learns curvature only in the
  directions of the steps taken.
- Not included: trust-region or filter globalization, restoration of the
  nonlinear constraints beyond the elastic subproblem, sparse or matrix-free
  subproblems, warm-started QPs, row-norm scaling inside the solve (the block
  and variable scales of the problem enter only the scaled KKT measure), and
  the optional SciPy SLSQP comparison.

## Verification evidence

Commands run at the repository root (base 9c55d815) with
`PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_sqp.py` (Python 3.12.1): see the package notes
  for the final counts; `python -m unittest test_sqp` under the uv-managed 3.11.
- Oracles: the closed forms of `math_infra_oracles` (MI-23 to MI-30); KKT
  residuals recomputed in `Fraction` from the returned point and multipliers
  (MI-23, 24, 25, the elastic case); exact active-set enumeration of 20
  strictly convex QPs; the interior-point method as a second solver; an
  independent damped BFGS in `Fraction` (60 random pairs, damped and undamped,
  positive definiteness by leading minors, `B_+ s = r`); the Lagrangian
  Hessian `4 I` of MI-25 from the oracle against the BFGS matrix; the exact
  Farkas check of MI-27; the merit of every accepted record recomputed from
  its own objective, infeasibility and penalty.
- Negative controls (kept out of the commit): the table is in the package notes.
- `ruff check` and `ruff format --check` on the new files; `mypy --strict` on
  `sqp.py`.
- `tests/test_documentation_contract.py`, `tests/test_architecture.py`,
  `tests/test_stability.py`, `tests/test_api_reference.py`,
  `tests/test_math_reference.py` and `tests/test_oracle_registry.py`; the API
  reference, the signature snapshot and the math reference were regenerated.
