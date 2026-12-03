# ADR-0345: Exact discrete sensitivities of fixed-step RK4 and of an event time

- Status: Accepted (experimental APIs)
- Date: 2026-12-04

## Context

`numerics.integrate_fixed_step` and `numerics.integrate_to_event` integrate
`x' = f(t, x)` with a fixed step (Euler, Heun, RK4) and locate an event
`g = 0` inside the last step on a cubic Hermite interpolant of the state.
`inverse.ode_sensitivity` integrates forward sensitivities at output times
with RK4 on the augmented system. Neither gives the derivative of an event
time or of an event state with respect to a parameter, and neither says which
derivative a user obtains: that of the exact flow, of the discrete map, or of
the locator. A simulator whose quantity of interest is "the state when the
package reaches the ground" needs `dt*/dtheta`, and a gradient-based
calibration needs it to be the derivative of what is actually computed.

No source was read for this change. The Runge-Kutta step, the Hermite
interpolant and the Illinois root are the existing code
([EQ-NUM-ODE-001], [EQ-NUM-ODE-002]); the stage-wise tangent, the event
derivative and the refusal rules are derived here.

## Decision

1. **New module `numerics.ode_event_sensitivity`**, standard library only,
   layer 0 (it imports `numerics.autodiff` and the interpolation helpers of
   `numerics.ode`). Public names, exported from `probstat.numerics`:
   `rk4_state_sensitivity`, `FixedTimeSensitivity`, `rk4_event_sensitivity`,
   `EventSensitivity`, `NonTransversalEventError`. The module docstring states
   that it is experimental inside a stable package, as `numerics.autodiff`
   does (ADR-0065); `PACKAGE_STABILITY` has package entries only, and
   `tests/test_stability.py` requires its keys to equal the set of packages, so
   no module entry is added there.
2. **Exact tangent of the discrete step** [EQ-NUM-ODE-004]. The state is
   advanced by the same floating-point expressions as `_advance` in
   `numerics.ode`, so it is bitwise the state of `integrate_fixed_step`. With
   stage states `y_1 = x_n`, `y_2 = x_n + (h/2) k_1`, `y_3 = x_n + (h/2) k_2`,
   `y_4 = x_n + h k_3` and slopes `k_i = f(t_i, y_i, theta)`, differentiating
   each stage by the chain rule gives the stage derivatives
   `Y_1 = S_n`, `Y_2 = S_n + (h/2) K_1`, `Y_3 = S_n + (h/2) K_2`,
   `Y_4 = S_n + h K_3` with `K_i = f_x(y_i) Y_i + f_theta(y_i)`, and
   `S_(n+1) = S_n + (h/6)(K_1 + 2 K_2 + 2 K_3 + K_4)`. `f_x` and `f_theta` at
   a stage come from user callables (`jacobian_y`, `jacobian_theta`, both or
   neither) or, by default, from one evaluation of `f` on dual numbers seeded
   in `x` and `theta` (`numerics.Dual`, which the right-hand side must support
   through arithmetic operators and `admath`).
3. **Event derivative** [EQ-NUM-ODE-005]. The first step with `g_(n+1) <= 0`
   holds the event. The time `t*` is the Illinois root of `g` on the cubic
   Hermite interpolant of the state (`numerics.ode._hermite` and `_illinois`,
   imported, not copied). The sensitivity `S` is interpolated on the same
   step by the cubic Hermite interpolant with the slopes `S' = f_x S +
   f_theta` (entry by entry). For `G(t, theta) = g(t, x(t; theta), theta)`,
   differentiating `G(t*(theta), theta) = 0` gives
   `dt*/dtheta = -(g_x S + g_theta)/(g_t + g_x f)`, and the state at the event
   `x(t*(theta); theta)` has the total derivative `S + f dt*/dtheta`; every
   factor is evaluated at `t*` and the interpolated state. **This is the
   derivative of the continuous event equation under the discrete flow
   approximation, not the derivative of the Hermite locator's output.** The
   two differ by interpolation and flow errors of order `h^4`; the record
   carries a `derivative_of` string that says so.
4. **Refusals** [EQ-NUM-ODE-006]. A crossing is refused with
   `NonTransversalEventError` (a `ValueError`) unless the rate
   `r = g_t + g_x f` at `t*` satisfies `r < 0` and `-r > tol max(c, q)` with
   `c = |g_t| + sum |g_x,i f_i|` and `q = g(t_0)/max(t* - t_0, h)`
   (default `tol = 1e-6`). Because a double root such as `g = (x - 1/2)^2`
   never reaches `g <= 0` on the grid, a second check runs on every step on
   which the rate goes from negative to non-negative: the minimum of the cubic
   Hermite interpolant of `g` (from the values and the rates at both ends,
   cost nothing more than the derivatives already computed) is compared with
   `grazing_tolerance * g(t_0)` (default `1e-6`), and a step at or below it is
   refused as a touch of zero (this also catches a pair of roots inside one
   step). Without the check the integration would run to `max_steps` and end
   in a `RuntimeError`, which is not a statement about the derivative. Neither
   threshold is an accuracy statement: at the transversality threshold the
   sensitivity is amplified by about `1/tol`. `RuntimeError` is raised when no
   event occurs within `max_steps`, as in `integrate_to_event`.
5. **Fixed-time sensitivity** `rk4_state_sensitivity` returns the grid states
   and the exact tangent of the discrete map at every grid point, with
   `initial_sensitivity` for a state that depends on `theta`. The record counts
   right-hand-side calls (4 per step in forward mode) and user-Jacobian calls.
6. **Not provided**, stated in the module: other methods than RK4, adaptive
   steps, resets, several events, an adjoint (reverse) sweep, a smooth surrogate
   of the event. Default behaviour of every existing function is unchanged;
   `GradientEvaluator` is not touched.

## Consequences

- A calibration against an event time can use the gradient of the quantity the
  integrator computes. The derivative of the located time and the derivative of
  the continuous event equation under the same flow differ at `O(h^4)`; the
  tests measure it (below) and the docstrings say it.
- The forward-mode default costs a dual-number evaluation per stage:
  about 17 times the time of `integrate_fixed_step` for one state and one
  parameter (below). Supplying `jacobian_y` and `jacobian_theta` avoids the
  dual numbers; a reverse-mode (adjoint) sweep for many parameters and a scalar
  quantity of interest is not provided.
- `inverse.ode_sensitivity` is unchanged. Its augmented RK4 gives the same
  tangent at the output times when the Jacobians are exact (tested to `1e-12`),
  which confirms that Runge-Kutta steps commute with differentiation with
  respect to a parameter; it has no event.
- The generated mathematical reference (`docs/math-reference`) lists the three
  new equation records only after `tools/generate_math_reference.py` is run;
  `tests/test_math_reference.py` fails until it is.

## Verification evidence

`tests/test_ode_event_sensitivity.py` (34 tests, AF-08 and further analytic
cases). Numbers come from the commands run for this change.

- Exact discrete closed form (AF-08): for `x' = -theta x`, `theta = 2`,
  `x_0 = 1`, `h = 1/8` the state and sensitivity are `x_N = R^N` and
  `-h N R^(N-1) R'(z)` with `R(z) = 1 + z + z^2/2 + z^3/6 + z^4/24`,
  `z = -theta h`, in `Fraction` arithmetic: `x_8 = 0.13534614195713252` against
  the code's `0.13534614195713254`, and `dx_8/dtheta = -0.1353178564520213`
  against `-0.1353178564520213` (relative differences `2.2e-16` and `0`). Every
  grid point of a 16-step run agrees to `1e-14` (state) and `1e-13`
  (sensitivity) relative; the state equals `integrate_fixed_step`'s state
  exactly.
- AF-08 fixed time, steps `0.2, 0.1, 0.05`: errors of `x(1)` against `e^-2`
  `8.07e-5, 4.27e-6, 2.45e-7` (fitted slope 4.18), errors of the sensitivity
  against `-e^-2` `1.35e-4, 6.76e-6, 3.78e-7` (slope 4.24); the test asserts a
  slope in (3.8, 4.4).
- The sensitivity equals a Richardson-extrapolated central difference of the
  same discrete map (`h = 0.1`, 10 steps) within `1e-9` relative; at `h = 0.5`
  (2 steps) it is `-0.1353178...` far from `-e^-2` by more than `1e-3`
  (asserted), showing that it is the derivative of the discrete map.
- AF-08 event, `g = x - 1/2`, `h = 0.01`: `t* = 0.3465735905812373` against
  `ln 2 / 2 = 0.34657359027997264`, `dt*/dtheta = -0.17328679444899248` against
  `-ln 2 / 4 = -0.17328679513998632`, total event-state derivative `0.0`, rate
  `-1.0`. Over `h = 0.16, 0.08, 0.04, 0.02` the errors of `t*` are
  `3.38e-5, 1.46e-6, 8.45e-8, 5.03e-9` (slope 4.23) and of `dt*/dtheta`
  `7.47e-5, 3.39e-6, 1.94e-7, 1.15e-8` (slope 4.21); the test asserts slopes in
  (3.5, 4.8) because the interpolation constant depends on where the event
  falls in its step. The located time and state equal those of
  `integrate_to_event` to `1e-14`.
- Existing locator: a central difference (`1e-6`) of the event time of
  `integrate_to_event` at `h = 0.05` differs from the new `dt*/dtheta` by less
  than `2e-6` (asserted), and the new value is within `1e-6` of `-ln 2 / 4`.
- Grazing: `g = (x - 1/2)^2` is refused for steps `0.2, 0.05, 0.013` with
  `NonTransversalEventError` (at `h = 0.05`: "the interpolated minimum
  -6.44e-08 on [0.3, 0.35]"). A crossing at rate `-2e-9` (`x' = -theta (x - a)`,
  `a = 0.5 - 1e-9`) is refused by the transversality rule at the default
  tolerance and accepted with `transversality_tolerance = 1e-12`.
- Second analytic case, `x'' = -theta x` from `(1, 0)`, `theta = 1.3`: the
  fixed-time sensitivity at `t = 2` converges with slopes in (3.6, 4.6)
  (the leading error coefficient of `dv/dtheta` passes through zero near
  `t = 1.2` and of `dx/dtheta` near `t = 2.4`, where a fit is not 4);
  the event `x = 0` has `t* = pi/(2 sqrt(theta))`,
  `dt*/dtheta = -pi/(4 theta^(3/2))` and total state derivative
  `(0, -1/(2 sqrt(theta)))`, with errors of `3.1e-9`, `4.8e-9`, `4.7e-10` at
  `h = 0.02` and fitted slopes in (3.4, 5.0). At `theta = 1`, `h = 0.01`:
  `t* = 1.5707963269257483` (`pi/2 = 1.5707963267948966`),
  `dt*/dtheta = -0.7853981631357506` (`-pi/4 = -0.7853981633974483`).
- Other cases: two parameters (`x' = -a x + b`, both columns, slopes in
  (3.6, 4.6)); an initial sensitivity (`x(0) = theta`, exact `Fraction`
  closed form to `1e-13`); `g_t` (`g = x - 0.8 + 0.1 t`, exact event by
  bisection, `dt*/dtheta` to `1e-8`); `g_theta` (`g = x - theta/4`, exact
  `t* = (ln 4 - ln theta)/theta`); user Jacobians against dual numbers to
  `1e-14` (48 Jacobian calls for 12 steps); a user event gradient; an
  `admath` right-hand side against a Richardson difference of the discrete
  map to `1e-9`; the existing `inverse.ode_sensitivity` to `1e-12`.
- Work counts: fixed time 4 right-hand-side calls per step (`40` for 10
  steps); event `4 steps + 2`.
- Cost: `1000` steps of `x' = -2 x` take `0.0079 s` with `integrate_fixed_step`
  and `0.141 s` with `rk4_state_sensitivity` (mean of 20 runs, one state, one
  parameter, Windows, Python 3.12).
- Refusals: `step` zero, negative, infinite, nan; `steps` negative, float,
  bool; empty or non-finite `theta` or `y0`; a non-real entry; a wrong-length
  slope or Jacobian; only one Jacobian; an initial sensitivity of the wrong
  shape; a state that overflows; `g(t_0) <= 0`; no event within `max_steps`
  (`RuntimeError`); `math.exp` on a dual (`AutodiffUnsupportedError`); invalid
  tolerances and `max_steps`.
