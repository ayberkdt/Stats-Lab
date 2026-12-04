# ADR-0369: Reverse-mode gradient of a cost at the terminal event of a fixed-step RK4 flow

- Status: Accepted (experimental API; no change to the output of existing code)
- Date: 2026-12-04

## Context

`numerics.rk4_event_sensitivity` (ADR-0345) differentiates the located event
of the discrete RK4 flow in forward mode: it carries an `n x p` sensitivity
through every stage, so its cost grows with the number of parameters `p`.
`numerics.rk4_adjoint_gradient` (ADR-0353) gives the exact gradient of a
scalar objective of the same flow in reverse mode, with a number of
evaluations independent of `p`, but its objective is a sum of costs at grid points: it does not know
about an event time. What was missing is the gradient with respect to `theta`
of a scalar cost evaluated at the event, `J(theta) = phi(t*, x(t*), theta)`,
where `t*` is the first crossing of an event function `g(t, x, theta)` from
positive to non-positive, by a reverse sweep.

No source was read for this change. The jump term is derived here
([EQ-NUM-ODE-009]) from the implicit function theorem applied to the equation
that the existing locator solves, and from the chain rule through the Hermite
weights and the four stages of the event step. The classical references
([REF-HAIRER-NORSETT-WANNER-1993, Sections II.1 and II.6],
[REF-GRIEWANK-WALTHER-2008, Chapter 3]) are cited as background and were not
read.

## Decision

1. **What is differentiated.** The located event of the discrete RK4 flow, the
   object whose forward derivative is `event_derivative="locator"` of
   [EQ-NUM-ODE-005]: the grid states `x_k` and slopes `f_k` of the RK4 map, the
   index `n` of the first grid step with `g_(n+1) <= 0`, the cubic Hermite
   interpolant `x_h` of that step and the root `t*` of
   `g(t, x_h(t), theta) = 0` found by the same Illinois locator. The grid, the
   event step `n` and the branch of `g` are held fixed. `t*` is treated as the
   exact root of the cubic event equation: the formula is the implicit-function
   derivative of that root, evaluated at the Illinois iterate, which agrees
   with the root to rounding (its bracket is below `1e-15` of the step); the
   difference is of the order of the distance of the iterate from the root.
   The iterate itself, a bracketing program, has no useful derivative. It is not the
   derivative of the continuum event time of the exact flow: the two differ by
   the discretisation error of the flow and of the interpolant (`O(h^3)` for
   the time slope of the cubic, see Verification evidence). The `"flow"`
   variant of the forward routine is not offered.
2. **Derivation of the jump term (derived here).** Let `s` be the fraction of
   the event step, `x_h = h00 x_n + h10 h f_n + h01 x_(n+1) + h11 h f_(n+1)`
   with the weights at `s`, `D = dx_h/dtheta` at fixed `t` (the same as the
   interpolated sensitivity of the forward routine), `v = dx_h/dt` at `t*`,
   `r = g_t + g_x v`. Differentiating `G(t*, theta) = g(t*, x_h(t*; theta),
   theta) = 0` gives `dt*/dtheta = -(g_x D + g_theta) / r`. For
   `J = phi(t*, x_h(t*), theta)`:
   `dJ/dtheta = phi_theta + phi_x D + (phi_t + phi_x v) dt*/dtheta`
   `= (phi_theta - mu g_theta) + (phi_x - mu g_x) D`, with the scalar
   `mu = (phi_t + phi_x v) / r`. Put `c = phi_x - mu g_x`. Then
   `D = h00 S_n + h10 h K_n + h01 S_(n+1) + h11 h K_(n+1)` with
   `K_k = f_x(t_k, x_k) S_k + f_theta(t_k, x_k)` and
   `S_(n+1) = Phi_x S_n + Phi_theta`, so `c' D` is evaluated in reverse by
   pulling `c` back: `a_1 = h11 h c` and `a_0 = h10 h c` go through the
   vector-Jacobian products of `f` at `(t_(n+1), x_(n+1))` and `(t_n, x_n)`
   (`(gy_1, gt_1)`, `(gy_0, gt_0)`), the cotangent of `x_(n+1)` is
   `w = h01 c + gy_1`, it goes through the four stages of the event step
   (the backward step of ADR-0353, `(Phi_x' w, Phi_theta' w)`), and
   `lambda_n = h00 c + gy_0 + Phi_x' w`. The parameter part is
   `(phi_theta - mu g_theta) + gt_1 + gt_0 + Phi_theta' w`. The remaining
   terms are those of ADR-0353 over the `n` steps before the event step.
3. **The smooth part reuses the checkpointed sweep.** After the event step has
   been reversed, `rk4_adjoint_gradient` is called on the first `n` steps with
   a terminal cost that is linear in the state and the parameters,
   `psi(x, theta) = lambda_n . x + seed . theta`. On the tape its gradient is
   exactly `(lambda_n, seed)`, so the sweep carries `lambda_n` backward and
   adds `seed`, `initial_sensitivity` and the checkpointing, with no second
   copy of the recursion. When the crossing is in the first step (`n = 0`) no
   sweep is needed and the gradient is `seed + S_0' lambda_0`. The existing
   function is called, not changed.
4. **The event search is a forward pass, the same screening as the forward
   routine.** The grid is integrated step by step with the step of
   `rk4_adjoint_gradient`; at each grid point `g` and `dg/dt = g_t + g_x f`
   are evaluated, a step on which `g` dips towards zero or below without a
   crossing is screened by the rule of [EQ-NUM-ODE-006], and the first step
   with `g_(n+1) <= 0` is located by the same Illinois root on the same cubic.
   To avoid a second copy of those rules, three pieces of the forward module
   were extracted into private helpers and are now called from both routines:
   `_screen_step` (the dip and touch checks), `_locate_fraction` (the root on
   the cubic) and `_require_transversal` (the transversality rule). The
   extraction moves code without changing it; see "No behaviour change".
5. **Derivatives of `g` and `phi`.** On the reverse tape (one recording and
   sweep per evaluation, independent of `p`), unless a user `event_gradient`
   is given (then the forward module's code path is used). The forward routine
   uses dual numbers of width `1 + n + p` for `g`; here the cost of the event
   evaluations at every grid point does not grow with `p` in number (the work
   of one evaluation still does).
6. **Horizon.** `max_steps` (default 1,000,000, as in the forward routine) is
   the largest number of steps tried; `rk4_adjoint_gradient`, called for the
   smooth part, takes the exact number of steps before the event step.
   The refusals follow.
7. **Refusals.** `NonTransversalEventError` (rate `dg/dt` not clearly negative
   at `t*`, or a touch of zero) and `UnresolvedEventError` (a pair of
   crossings inside one step), both as the forward routine and with the same
   messages; `RuntimeError` when no event occurs within `max_steps` steps;
   `ValueError` when `g(t0) <= 0`, for non-finite or wrongly shaped inputs, a
   non-finite state, event, cost or derivative, `step`, `max_steps`,
   `checkpoint_interval` or tolerances out of range, only one of `vjp_y` and
   `vjp_theta`; `TypeError` for a non-real entry and for the unknown keyword
   of a reset (the signature has no way to express a reset, and none is
   provided);
   `AutodiffUnsupportedError` naming the right-hand side, the event function
   or the cost when one is not traceable on the tape.
8. **Result.** `EventAdjointGradient`: objective, gradient, `dJ/dx_0`, event
   time, interpolated event state, event rate `r`, the multiplier `mu`, the
   number of steps, and the counts of the smooth sweep (`recomputed_steps`,
   `checkpoints_stored`, `peak_states_stored`) and of evaluations
   (`rhs_evaluations`, `vjp_evaluations`, `event_evaluations`), with a label
   stating what is differentiated. The derivative of the event time for every
   parameter (`dt*/dtheta`) is not returned by this routine; it is the output
   of the forward routine.
9. **Not covered.** Resets and the saltation term of a reset map, several
   events and a change of event order, adaptive steps, other methods than RK4,
   a time-varying parameter, the `"flow"` derivative (the discretisation-
   independent denominator), a cost that depends on the event step through a
   running integral, an optimal checkpoint schedule, and any statement about
   the derivative at a parameter where the event step changes (the objective
   is only piecewise smooth there; the routine differentiates the branch it
   finds).
10. **Stability.** The module `numerics.ode_event_adjoint` lives in a stable
   package; it must be registered as experimental in
   `probstat.foundations.stability.MODULE_STABILITY` (done at integration; the
   file is not touched by this change).

## Consequences

- A gradient of a cost at an event costs a fixed number of right-hand-side
  evaluations and vector-Jacobian products per step, independent of `p`: for
  `c = 1` and `N` steps up to and including the event step, `1 + 5 N`
  evaluations for the search, `3` for the event step and `7 (N - 1)` for the
  sweep (`4 (N - 1)` forward and `3 (N - 1)` stage points), with `6 + 4 (N - 1)`
  vector-Jacobian products (two for the interpolant ends, four for the event
  step). The forward work is about twice that of a plain sweep because the
  search and the sweep each integrate the steps before the event; the counts
  are asserted in the tests.
- Measured on one machine (Python 3.12.1, pure Python, `x' = A x`, `p = n^2`,
  event `x_0 = 0.4`, cost `t* + x_1^2`, step 0.05, 23 steps, median of 3; script
  run by me, kept outside the repository): `n = 3`, `p = 9`: reverse with the
  tape 25.4 ms, reverse with user products 10.4 ms, forward routine 53.8 ms;
  `n = 6`, `p = 36`: 53.5, 21.1 and 627.3 ms; `n = 10`, `p = 100`: 129.0, 46.0
  and 3856.6 ms; `n = 14`, `p = 196`: 280.1, 78.1 and 12606.2 ms. The two
  routes agree to a relative 1.5e-15, 5.5e-15, 1.6e-16 and 1.6e-16 (largest
  componentwise difference over the largest component of the forward gradient
  contracted with the cost). These compare this implementation with that one,
  both exact for the same discrete object; they are no claim for other
  right-hand sides, horizons or machines.
- The gradient is the derivative of the computed event; it matches the
  continuum derivative only up to the discretisation error. The error of the
  time slope of the cubic limits it to third order in `h` (measured below),
  although RK4 itself is fourth order.
- The extracted helpers make the forward routine call three small functions
  instead of inline code; its results, messages and counts are unchanged.

## No behaviour change

The only edits to existing code are the extraction of `_screen_step`,
`_locate_fraction` and `_require_transversal` in
`numerics/ode_event_sensitivity.py`, the export of two names in
`numerics/__init__.py`, and a sentence in the docstring of
`numerics/ode_adjoint.py`. Existing public signatures, defaults, numerical
output and messages are unchanged:

- A copy of the base commit (`git archive fc630761 src`, extracted to a scratch
  directory outside the repository) and the new tree were run on the same
  script, which dumps the hexadecimal form of every float of
  `rk4_event_sensitivity` (both derivative modes, three models, one with
  `admath.exp` and `admath.sin`), `rk4_state_sensitivity` (three models) and
  `rk4_adjoint_gradient` (three models, checkpoint interval 2) and the
  refusal messages: the two JSON files are byte-identical (`cmp`).
- The committed tests freeze eight digests of the same results taken from the
  base commit for the arithmetic-only models (no library function enters the
  hashes) and two refusal messages.

## Verification evidence

All commands from the repository root with `PYTHONPATH="src;tests"`.

- `python -m pytest tests/test_ode_event_adjoint.py -q -p no:cacheprovider`:
  35 passed (Python 3.12.1). Under Python 3.11.15
  (`python.exe -m unittest test_ode_event_adjoint test_ode_event_sensitivity
  test_ode_adjoint`): 118 tests, OK.
- What the tests assert, with independent expected values:
  - a falling body (`x'' = -g`, `theta = (g, h_0, v_0)`, initial state through
    `initial_sensitivity`): RK4 and the Hermite cubic reproduce a quadratic,
    so the discrete event is the exact one and there is no discretisation
    error; `t*`, `dt*/dtheta` (three components), the derivative of the impact
    velocity and of a cost with explicit `t`, `theta` and state dependence
    agree with the closed form `t* = (v_0 + sqrt(v_0^2 + 2 g h_0)) / g` to a
    relative `1e-11`; `dJ/dx_0` equals `dt*/dh_0` and `dt*/dv_0`;
  - linear decay `x = 1/2`: the gradient of `phi = t*` equals the complex-step
    derivative of an independent RK4, Hermite and secant locator to
    `1e-10` at three step sizes (the derivative of the computed event time);
    its error against the continuum `-ln 2 / 4` is stated separately, with
    the event pinned at the fraction 0.3 of its step (`h = (ln 2 / 2) / (m +
    0.3)`, `m` = 8, 16, 32, 64): `error / h^3` is 0.01173, 0.01067, 0.01017,
    0.00994 and the log-log slope 3.080 (asserted: ratio 0.009 to 0.013, slope
    2.9 to 3.2, which exclude order 2 and order 4); at the fraction 0.5 the
    slope is 4.07 (asserted above 3.8), because the leading error of the time
    slope of a cubic Hermite interpolant carries the factor `s (1 - s) (1 - 2
    s)`; the gradient of `phi = theta t*`, whose continuum value is zero, is
    1.81e-6, 2.12e-7, 2.56e-8, 3.14e-9 on the same ladder (ratio to `h^3`
    0.0249 to 0.0200, slope 3.10; asserted ratio 0.015 to 0.04, slope 2.9 to
    3.3); without the jump term it would be `ln 2 / 2`;
  - the full jump term against an independent complex-step oracle on a damped
    pendulum with an event `x_0 + theta_2 t = 0.1` (so `g_t` and `g_theta` are
    non-zero), a cost with `t`, `x` and `theta`, and an initial state that
    depends on `theta_1`: the oracle is written in the test (own RK4, own
    Hermite cubic, bisection then complex Newton steps to convergence, step
    `1e-30`) and shares no code with the module; relative agreement 9e-16 to
    6.3e-14 at `h` = 0.07 and 0.013 (asserted 1e-12);
  - an event exactly on a grid point (`g = 0.3 - t`, `h = 0.1`): the gradient
    equals the forward routine's to `1e-12` and `t*` is bitwise equal;
  - the forward routine `rk4_event_sensitivity` on the same discrete object,
    contracted with the cost by the chain rule written in the test: forced
    oscillator with an event that depends on `t` and `theta` (three step
    sizes), initial state depending on `theta`, Lotka-Volterra (four
    parameters), a 4 x 4 linear system (16 parameters), the event in the
    first step; relative `1e-11` (`1e-10` for 16 parameters), the event time
    bitwise equal; user `vjp_y`, `vjp_theta` and `event_gradient` equal the
    tape routes to `1e-12`;
  - central differences of the same discrete objective from
    `integrate_to_event`: relative `1e-8` (forced oscillator) and `1e-7`
    (Lotka-Volterra, `dJ/dx_0`), and a Taylor slope between 1.8 and 2.2 for
    `delta = 0.04, 0.02, 0.01, 0.005`;
  - checkpoint intervals 2, 3, 5, `N - 1` and `N + 6` give a gradient,
    objective and `dJ/dx_0` that are bit-identical to `c = 1`, and the counts
    follow [EQ-NUM-ODE-008] for the steps before the event step; the total
    evaluation counts follow the formulas of Consequences;
  - the refusals of Decision 7 (an unknown reset keyword, no event within the horizon, a zero
    and an upward rate, a touch, an unresolved pair of crossings, `g(t0) <=
    0`, 17 invalid argument sets, untraceable right-hand side, event and
    cost, a blow-up);
  - mutation checks: with the jump multiplier set to zero 18 of the 35 tests
    fail; dropping the explicit `-mu g_theta` term, 5 fail; replacing the
    cotangent `c` by `phi_x`, 18 fail; dropping the vector-Jacobian product at
    the end of the interpolant, 18 fail; dropping the product at the start,
    17 fail; using `f(t*, x*)` for the time slope (the `"flow"` derivative), 13
    fail.
- `python -m pytest tests/test_ode_event_adjoint.py
  tests/test_ode_event_sensitivity.py tests/test_ode_adjoint.py
  tests/test_documentation_contract.py tests/test_architecture.py
  tests/test_stability.py tests/test_api_reference.py
  tests/test_release_evidence.py -q -p no:cacheprovider`, after
  `python tools/generate_api_reference.py` and
  `python tools/generate_api_signatures.py`: 199 passed, 89 subtests passed.
- `python -m ruff check` and `python -m ruff format --check` on the four
  Python files of this change plus `ode_adjoint.py` (docstring edit): clean;
  `python -m mypy --strict src/probstat/numerics/ode_event_adjoint.py
  src/probstat/numerics/ode_event_sensitivity.py
  src/probstat/numerics/ode_adjoint.py`: no issues found in 3 source files.
- The existing suites `tests/test_ode_event_sensitivity.py` and
  `tests/test_ode_adjoint.py` (83 tests) pass after the extraction.
- The base-identity comparison of the extracted helpers was rerun after this
  revision: the two dumps are byte-identical.
