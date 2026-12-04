# ADR-0353: A reverse (adjoint) sweep through the fixed-step RK4 flow with uniform checkpointing

- Status: Accepted (experimental API; no change to existing code)
- Date: 2026-12-04

## Context

ADR-0345 added the forward tangent of the fixed-step RK4 map
(`numerics.rk4_state_sensitivity`) and the event sensitivity built on it. The
forward tangent carries an `n x p` sensitivity matrix through every stage, so
the cost of the gradient of a scalar objective grows with the number of
parameters `p`. For a scalar objective of a flow with many parameters (a
10 x 10 system matrix has 100) the reverse mode is the cheaper route
(ADR-0343 added the tape in `numerics.reverse_autodiff`). What was missing is
a reverse sweep that is the exact derivative of the discrete RK4 objective,
not a discretisation of the continuous adjoint equation: the two differ by the
global error of the method and the second one is not the gradient of the
number the program computes. The memory of a plain reverse sweep is one state
per step; for long horizons a checkpointed variant must keep fewer states and
recompute the rest, deterministically.

No source was read for this change. The recursion is the chain rule through
the four stages of the step already fixed by [EQ-NUM-ODE-001] and differentiated
forward in [EQ-NUM-ODE-004]; it is derived here as [EQ-NUM-ODE-007]. The
checkpoint bookkeeping [EQ-NUM-ODE-008] is counting. The classical references
([REF-GRIEWANK-WALTHER-2008, Chapter 3], [REF-HAIRER-NORSETT-WANNER-1993,
Section II.1]) are cited as background and were not read. The specification
this work package came from is a proposal and is not cited as a source.

## Decision

1. **One function, `numerics.rk4_adjoint_gradient`, and a frozen result
   `numerics.AdjointGradient`.** Objective
   `Q = psi(x_N, theta) + sum_(k=0..N) l_k(x_k, theta)` over the map
   `x_(k+1) = Phi_k(x_k, theta)` of the actual RK4 step. `psi` is
   `terminal_cost(x, theta)`, `l_k` is `running_cost(k, t, x, theta)` plus,
   at the indices of `observations`, the weighted least-squares term
   `(1/2) sum_i w_i (h_i - y_i)^2` with an optional `observation_map`. The
   running sum includes `k = N`; `psi` is separate (so `lambda_N = psi_x +
   l_(N,x)`). An initial state that depends on `theta` is given by
   `initial_sensitivity` (the same `n x p` argument as the forward routine),
   and `lambda_0 = dQ/dx_0` is returned.
2. **The step is reversed stage by stage.** The backward step recomputes the
   stage points `y_2, y_3, y_4` from `x_k` (three right-hand-side
   evaluations) and sweeps the stages `4, 3, 2, 1`, one vector-Jacobian
   product each, exactly as written in [EQ-NUM-ODE-007]. It reuses the
   forward module's `_Model` (validated right-hand-side call and counter),
   `_vector`, `_matrix` and `_positive`; the RK4 expressions are those of
   `integrate_fixed_step`, in the same order, so the final state is bitwise
   that of `integrate_fixed_step` (tested). No second RK4 *scheme* exists;
   the forward module's step also carries the tangent and cannot be reused
   for a state-only sweep, so the state-only step and the stage points are
   written once in the new module.
3. **Vector-Jacobian products.** By default the right-hand side is recorded
   on the tape of `numerics.reverse_autodiff` (`vector_jacobian_product` on
   the concatenation `(x, theta)`); one recording and sweep per stage. A
   right-hand side that converts a variable to `float` raises
   `AutodiffUnsupportedError` with a message naming the two remedies
   (`admath`, or `vjp_y` and `vjp_theta`). Callers may pass both `vjp_y(t, x,
   theta, w) = w' f_x` and `vjp_theta(t, x, theta, w) = w' f_theta`, or
   neither. The cost functions are always differentiated on the tape.
4. **Checkpointing.** `checkpoint_interval = c` (default 1) stores
   `x_0, x_c, ...` below `N`; the backward sweep recomputes each segment from
   its checkpoint by the same forward step. Recomputation repeats the same
   floating-point operations on the same inputs, there is no random draw, so
   the gradient, objective, `lambda_0` and final state are bitwise independent
   of `c` (tested for `c` = 1, 2, 3, 5, 7, 12 and 50 at `N` = 12). The result
   reports `checkpoints_stored`, `recomputed_steps`, `peak_states_stored`,
   `rhs_evaluations`, `vjp_evaluations`, `cost_evaluations` and
   `cost_gradient_evaluations`; the first three and the evaluation counts
   follow the formulas of [EQ-NUM-ODE-008] and are asserted against them.
   The schedule is uniform; no optimal (binomial) schedule is implemented and
   none is claimed.
5. **Refusals** (`ValueError` unless stated): empty, non-finite or
   wrong-length `y0`, `theta`, `initial_sensitivity`, observation data and
   weights; `step` not finite and positive; `steps` or `checkpoint_interval`
   not an integer `>= 1` (`True` and floats are refused); an observation index
   outside `0..N`; non-positive weights; no cost term at all; only one of
   `vjp_y` and `vjp_theta`; a user product of the wrong length; a right-hand
   side of the wrong length; a non-finite slope, state, cost or gradient;
   `TypeError` for a non-real entry; `AutodiffUnsupportedError` for an
   untraceable right-hand side or cost.
6. **Not covered.** Events and resets (use `rk4_event_sensitivity`, forward
   mode), adaptive steps and the derivative of a step controller, methods other
   than RK4, a parameter that varies in time, the derivative of the observation
   times, a second-order (Hessian) sweep, and optimal checkpoint schedules.
7. **Stability.** The module `numerics.ode_adjoint` lives in a stable package;
   it must be registered as experimental in
   `probstat.foundations.stability.MODULE_STABILITY` (done at integration; the
   file is not touched by this change).
8. **No existing behaviour changes.** Public signatures, defaults, numerical
   output and seed streams of every existing routine are unchanged; the only
   edit outside new files is the export in `numerics/__init__.py`, the
   regenerated API reference and the equation records.

## Consequences

- A gradient of a scalar objective of an RK4 flow costs a fixed number of
  right-hand-side evaluations and vector-Jacobian products per step
  (`7 N` plain evaluations and `4 N` products for `c = 1`), independent of
  `p`. Measured on one machine (Python 3.12.1, pure Python, `x' = A x`,
  `N = 40`, scalar terminal cost, median of 5; script run by me, not stored in
  the repository): `n = 10`, `p = 100`: forward tangent 3278 ms, adjoint with
  the tape 150 ms (21.9 times faster), adjoint with user products 39.9 ms
  (82 times faster); `n = 14`, `p = 196`: 11244 ms, 178 ms, 38.9 ms. At
  `n = 3`, `p = 9`: 37.3 ms, 9.4 ms, 2.9 ms. The gradients agree with the
  forward tangent to a relative 5.5e-16, 3.7e-16, 2.7e-16 and 5.7e-16 (largest
  componentwise difference over the largest component) at `p` = 9, 36, 100 and
  196. These are timings of this implementation against that implementation,
  both exact for the same discrete objective, so no accuracy trade is
  involved; they are no claim for other right-hand sides, step counts or
  machines. The forward tangent reaches the same numbers by `4 N` evaluations
  of the right-hand side on dual numbers of width `n + p`; counts of calls hide
  that width, so time is the honest measure here.
- The tape is recorded afresh at every stage, so the constant per stage is
  large for a pure-Python tape; user products are 3.2 to 4.6 times faster than
  the tape in the runs above.
- Checkpointing trades memory for work: `c = 7` at `N = 40` stores 6 states,
  holds at most 12 at a time and repeats 34 steps (416 plain evaluations
  instead of 280), with the gradient identical in every bit to `c = 1`. At
  `N = 12` the peak is 12 states for both `c = 1` and `c = 12`; the saving
  appears for intermediate `c`: 7 for `c = 2`, 6 for `c = 3`, 7 for `c = 5`,
  8 for `c = 7` (the tests assert `ceil(N/c) + min(c, N) - 1`, which gives
  these values).
- The adjoint is the derivative of the discrete objective; it equals the
  gradient of the continuous problem only up to the global error of the
  method, as for the forward tangent.

## Verification evidence

All commands from the worktree `.claude/worktrees/eng-e13`, with
`PYTHONPATH="src;tests"` and `TMP`/`TEMP` set as in the engineering brief.

- `python -m pytest tests/test_ode_adjoint.py -q -p no:cacheprovider`: 34
  passed (Python 3.12.1). Under Python 3.11.15
  (`python.exe -m unittest test_ode_adjoint`): 34 tests, OK.
- `python -m pytest tests/test_ode_adjoint.py tests/test_documentation_contract.py
  tests/test_architecture.py tests/test_stability.py -q -p no:cacheprovider`:
  The same with `tests/test_api_reference.py`: 50 passed.
- `python tools/generate_api_reference.py` then
  `python -m pytest tests/test_api_reference.py -q -p no:cacheprovider`: 2
  passed.
- `python -m ruff check` and `python -m ruff format` on the three Python files
  of this change: clean; `python -m mypy --strict
  src/probstat/numerics/ode_adjoint.py`: no issues found in 1 source file.
- A first run of `tests/test_documentation_contract.py` failed because four
  `References:` sections of private helpers had no citation key; they were
  fixed before the commit (the contract needs a key even when no equation is
  evaluated).
- What the tests assert, with independent expected values:
  - decay `x' = -theta x`, `theta = 3/2`, `h = 1/8`, `N = 6`: objective and
    gradient against exact `Fraction` arithmetic of `x_k = x_0 R^k` with the
    RK4 stability polynomial (relative difference at most 1e-13), including an
    initial state `x_0 = a theta`, `lambda_0` against its exact value, and the
    user-product route against the tape;
  - Lotka-Volterra (four parameters, 12 steps, three observation indices and a
    terminal cost): objective against a rebuild from `integrate_fixed_step`,
    final state bitwise equal to `integrate_fixed_step`, gradient against the
    forward tangent of `rk4_state_sensitivity` (relative 1e-12), and a central
    difference of the same discrete objective whose error against the adjoint
    directional derivative has a log-log slope between 1.8 and 2.2 over
    `eps` = 0.04, 0.02, 0.01, 0.005;
  - a damped oscillator (two parameters) with a running cost on all points
    against the forward tangent;
  - the dot-product identity `<J v, w> = <v, J' w>` (relative 1e-12) and a
    negative control: a user `vjp_y` that forgets the transpose changes the
    gradient by more than 0.1 percent;
  - an initial state depending on four parameters through `initial_sensitivity`
    against central differences (relative 1e-6);
  - checkpoint intervals 1, 2, 3, 5, 7, 12 and 50 at `N = 12`: bitwise equal
    gradient, objective, `lambda_0` and final state; counts equal to
    `ceil(N/c)`, `N - ceil(N/c)`, `ceil(N/c) + min(c, N) - 1`, `7 N + 4 (N -
    ceil(N/c))` plain evaluations and `4 N` products;
  - a 10 x 10 parameter matrix (100 parameters): the tape adjoint, the
    user-product adjoint and the forward tangent agree (1e-12 of the largest
    component), and the adjoint counts are the same at `n = 3` and `n = 10`;
  - refusals for each rule of item 5.
- Review additions: an exact `Fraction` dual reference for `x' = theta t^3 x` with `t0 = 1/2`, and one for costs, observation map and an observation at index 0 that depend on theta; the mutants "stage products at the step-start time" and "drop psi_theta and l_theta" each fail one test. `lambda_0` is checked for finiteness, cost tracing failures name `admath`, weights without observations are refused.
- A mutation check: replacing the coefficient `h/2` of the stage-2 update of
  `fbar_1` by `h` made 9 of the first 29 tests fail.
