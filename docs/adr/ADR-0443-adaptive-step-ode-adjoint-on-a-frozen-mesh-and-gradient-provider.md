# ADR-0443: Adaptive-step ODE adjoint on a frozen mesh and a gradient provider

- Status: Accepted (one new experimental module; no existing function changes)
- Date: 2026-12-05

## Context

The reverse sweep of `numerics.rk4_adjoint_gradient` (ADR-0353) differentiates
the classical RK4 map on a fixed uniform step. Document 08 (time-dependent
systems) asks for adaptive time steps and warns that the derivative of the
accepted discrete step schedule is not the derivative of the controller's
decisions, and that the schedule must not be frozen quietly while claiming the
derivative of the adaptive algorithm. Document 07 asks that the ODE routes be
available through the gradient provider protocol (ADR-0373). The existing
providers cover fixed-step RK4 only (`Rk4AdjointProvider`). Events and resets
have their own verified routes for fixed-step RK4 (ADR-0369 and later) and are
out of scope here.

## Decision

1. **Module.** `uncertis.inverse.adaptive_adjoint` (experimental, exported from
   `uncertis.inverse`; the repository's existing RK4 routes, the reverse tape
   and the provider protocol are used read-only). Names: `ButcherTableau`,
   `BOGACKI_SHAMPINE_32`, `DORMAND_PRINCE_54`, `order_condition_residuals`,
   `verified_order`, `adaptive_integrate`, `AdaptiveSolution`,
   `AdaptiveStepError`, `TrajectoryObjective`, `frozen_mesh_adjoint`,
   `frozen_mesh_objective`, `FrozenMeshGradient`, `adaptive_adjoint_gradient`,
   `AdaptiveAdjointResult`, `frozen_vs_adaptive_gap`, `FrozenAdaptiveGap`,
   `AdaptiveAdjointProvider`, `GRADIENT_MEANING`.
2. **Embedded pairs.** Exact rational tableaus (Bogacki-Shampine 3(2),
   Dormand-Prince 5(4)). Their coefficients are classical and were not read for
   this work. They are therefore checked: `order_condition_residuals` evaluates
   the 17 rooted-tree conditions to order 5 and the row-sum condition in
   `Fraction` arithmetic, and `verified_order` returns the order actually
   reached (3 and 2, 5 and 4). A mistyped coefficient lowers it (tested). The
   tree-condition right sides `1/gamma(t)` are classical, not read. The
   conditions are checked against an independent rooted-tree count: the test
   file generates all rooted trees to order 6 itself (1, 1, 2, 4, 9, 20 trees,
   so 17 conditions to order 5), computes `gamma` and the elementary weights
   from `A` alone in `Fraction`, and finds that `b` and `b_hat` reach exactly
   orders 3 and 2 (Bogacki-Shampine) and 5 and 4 (Dormand-Prince). The
   stability-polynomial coefficients `b A^k 1 = 1/(k+1)!` for `k < order` are a
   further, partial check (the tall trees only).
3. **Controller (derived here from the standard step-size rule; classical, not
   read).** The propagated solution is the higher-order one. The error vector is
   `h sum_i (b_i - b_hat_i) k_i`; the weighted norm is the RMS of
   `e_i / (atol + rtol max(|x_i|, |x+_i|))`; a step is accepted when it is at
   most one; the next step is `h clip(safety err^(-1/(q+1)), 0.2, 5)` with `q`
   the lower order, capped at one right after a rejection, and never above
   `max_step`. A non-finite stage or error is a rejection with the smallest
   factor. Observation times are landed on exactly by shortening the step, so
   every observation is a mesh node. The pass raises `AdaptiveStepError` if a
   step falls below `min_step` (default `64 eps max(|t0|, |t_end|, 1)`) or the budget of tries is
   spent; it never returns an unfinished trajectory. A step that would leave a
   remainder of at most `min_step` before a landing time is stretched to land
   (so a rounding sliver of distance, for example from ten sums of 0.1, is not
   left as a step of its own and does not raise). Rejected steps are counted
   and their sizes recorded. The first-same-as-last stage is not reused (the
   count of right-hand-side evaluations is the plain one, `s` per try).
4. **Frozen-mesh discrete adjoint (derived here).** For an accepted mesh
   `t_0 < ... < t_N` with `h_k = t_(k+1) - t_k`, the map `Phi_k` applies the
   stages `Y_i = x + h sum_(j<i) a_ij k_j`, `k_i = f(t_k + c_i h_k, Y_i,
   theta)`, `x+ = x + h sum_i b_i k_i`. The reverse sweep for a cotangent `w`
   sets `kbar_i = h b_i w`, `xbar = w`, and for `i = s..1` takes
   `(g_y, g_theta) = (kbar_i' f_x, kbar_i' f_theta)` at `(t_i, Y_i)`, adds `g_y`
   to `xbar`, `g_theta` to the parameter accumulator and `h a_ij g_y` to
   `kbar_j` for `j < i`. This is exactly the discrete derivative of the stage
   map; it generalizes the RK4 sweep of EQ-NUM-ODE-007 to an arbitrary explicit
   tableau and variable steps. Only the stages the propagated solution depends
   on are evaluated and differentiated (the unused seventh Dormand-Prince stage
   and the fourth Bogacki-Shampine stage are not). Uniform checkpointing: the stored, recomputed and peak
   state counts follow EQ-NUM-ODE-008; the right-hand-side count is
   `(N + recomputed) s_b + N (s_b - 1)` with `s_b` the needed stages (the
   backward recomputation evaluates the stage states but the slope of a stage
   only where a later stage uses it, so one slope per step is not evaluated),
   which differs from the RK4 pattern of that equation, and the gradient is bitwise independent of the
   interval because a segment is recomputed with the same arithmetic. The
   objective is a terminal cost plus weighted least squares at observation
   nodes, differentiated on the reverse tape.
5. **What the gradient means.** The returned gradient is the derivative of the
   discrete map on the frozen accepted mesh. It is not the derivative of the
   adaptive algorithm: the dependence of the controller (the step sizes and the
   accept or reject pattern) on `theta` is ignored. Where the step count is
   locally constant the adaptive map is smooth but differs from the frozen map
   by the derivative of the step sizes with respect to `theta`; where the step
   count changes the adaptive map jumps and has no derivative. Every result
   carries the statement `GRADIENT_MEANING`. `frozen_vs_adaptive_gap` reports,
   at one point, the adjoint, a central difference of the frozen-mesh map (a
   check of the adjoint) and a central difference of the full adaptive map, with
   the step counts on the stencil. The gap is reported; no bound on it is
   claimed.
6. **Provider (MR-07-10).** `AdaptiveAdjointProvider` has the `route` attribute
   and `value_and_grad` of `GradientProvider` and returns the existing
   `GradientResult` with `method="adjoint"`, `exact=False` and `exact_note =
   GRADIENT_MEANING`, one backward sweep, and the counts of accepted and
   rejected steps, vector-Jacobian products, recomputed steps and stored
   checkpoints. When the caller supplies `vjp_y` or `vjp_theta`, the note also
   names them, as `Rk4AdjointProvider` does. `frozen_vs_adaptive_gap` refuses
   `initial_sensitivity` (its finite differences keep `y0` fixed). `exact=False` is deliberate: `exact` means the derivative of the
   program that ran, and the program that ran is the adaptive one. A consumer
   wrapped in `ExactOnlyProvider` therefore refuses this route.
7. **Out of scope, stated.** Events and resets (the existing fixed-step event
   routes are untouched and nothing here detects or differentiates an event),
   implicit or stiff integrators, differentiating the controller, dense output,
   optimal (binomial) checkpointing, a bound on the gap of point 5, and
   `t` or `h` as differentiable inputs. Observation times that are not nodes are
   refused rather than interpolated.

## Consequences

- Adaptive trajectories become usable in reduced-space gradient routes with an
  honest label; the fixed-step routes are unchanged.
- A consumer that wants the derivative of the adaptive program cannot get it
  from this module. At a loose tolerance the difference is visible (see
  Verification).
- Two passes are run (mesh search, then the frozen forward and backward sweeps);
  the mesh is the only thing passed between them, and the work of both is
  reported. The step map in the two passes is the same code, so the frozen
  forward sweep reproduces the adaptive final state bitwise (tested).

## Verification evidence

Commands run at the repository root (base 9d3ca1af):

- `PYTHONPATH="src;tests" python -m pytest tests/test_adaptive_adjoint.py -q -p no:cacheprovider`: 37 passed. The same file under the uv-managed Python 3.11:
  `python -m unittest tests.test_adaptive_adjoint`: 37 tests, OK.
- Order conditions in `Fraction`: verified orders 3 and 2 (Bogacki-Shampine) and
  5 and 4 (Dormand-Prince); a weight changed by 1/1000 or a coefficient `a_42`
  changed by 1/1000 gives verified order 0.
- Linear ODE `x' = -theta x` on a hand mesh: value and gradient equal the exact
  rational one-step map `R(-theta h)` (`R` from the tableau, derived in the test
  by repeated multiplication) to `1e-14` and `1e-13` for both pairs.
- Frozen-mesh adjoint against an independent forward-sensitivity integration
  (own stage loops, hand Jacobians) on a Lotka-Volterra system with an explicit
  time term, 2 states, 4 parameters, two observation nodes: agreement within
  `1e-9` relative, and with a central difference of the frozen map within `1e-6`.
- Checkpointing: `c` in 1, 2, 3, 5, 14, 40 on 14 steps: bitwise equal gradients;
  stored, recomputed and peak counts equal `ceil(N/c)`, `N - ceil(N/c)` and
  `ceil(N/c) + min(c, N) - 1`; vector-Jacobian products `N` times the needed
  stages (6 for Dormand-Prince, 3 for Bogacki-Shampine); right-hand-side
  evaluations `(N + recomputed) s_b + N (s_b - 1)`.
- Frozen versus adaptive, `x' = -2 x` on `[0, 2]`, `Q = x(2)`, Dormand-Prince,
  `atol = 1e-9`, fd step `1e-6`: the adjoint agrees with the central difference of
  the frozen map to relative `2.4e-10` (rtol `1e-2`) and `3.3e-11` (rtol `1e-6`);
  against the central difference of the full adaptive map the relative gap is
  `5.1e-2` at rtol `1e-2`, `2.3e-4` at `1e-4` and `1.6e-6` at `1e-6`, with the
  same step count on the stencil (6, 9 and 19 steps). Bogacki-Shampine: `1.0e-1`,
  `5.8e-4`, `5.8e-6` (6, 26, 121 steps). With a stencil of `0.1` the step count
  changes across the stencil (for example 8, 9, 10 at rtol `1e-4`) and the gap
  is `2.6e-2`. (Numbers from a run of `frozen_vs_adaptive_gap`; the tests assert
  looser margins.)
- Stiff-ish case `x' = -50 (x - cos t)`, first step 1.0, rtol `1e-6`, atol
  `1e-9`: Dormand-Prince 108 accepted and 6 rejected tries (first rejected sizes
  1.0, 0.2, 0.04), final error `9e-8`; Bogacki-Shampine 258 accepted and 10
  rejected, final error `1.3e-6`. Finite-time blow-up `x' = x^2`, `x(0) = 1` on
  `[0, 2]` raises `AdaptiveStepError`.
- Mutants killed by the test file: flipped sign of the parameter product,
  dropped state coupling between stages, missing `h` in the stage coupling, the
  stage time `t_k + c_i h` replaced by `t_k`, the first weight used for every
  `kbar_i`, an extra recomputed step in a checkpoint segment, and `xbar`
  initialized with zero instead of the cotangent (each fails at least one test).
- `ruff check`, `ruff format --check` on the two new files and `mypy --strict`
  on the new module: clean.
