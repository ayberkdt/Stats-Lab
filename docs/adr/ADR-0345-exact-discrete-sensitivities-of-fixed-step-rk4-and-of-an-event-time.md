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

1. **New module `numerics.ode.event_sensitivity`**, standard library only,
   layer 0 (it imports `numerics.autodiff.forward` and the interpolation helpers of
   `numerics.ode.fixed_step`). Public names, exported from `uncertis.numerics`:
   `rk4_state_sensitivity`, `FixedTimeSensitivity`, `rk4_event_sensitivity`,
   `EventSensitivity`, `NonTransversalEventError`, `UnresolvedEventError`. The module docstring states
   that it is experimental inside a stable package, as `numerics.autodiff.forward`
   does (ADR-0065); `PACKAGE_STABILITY` has package entries only, and
   `tests/test_stability.py` requires its keys to equal the set of packages, so
   no module entry is added there.
2. **Exact tangent of the discrete step** [EQ-NUM-ODE-004]. The state is
   advanced by the same floating-point expressions as `_advance` in
   `numerics.ode.fixed_step`, so it is bitwise the state of `integrate_fixed_step`. With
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
   Hermite interpolant `x_h` of the state (`numerics.ode.fixed_step._hermite` and
   `_illinois`, imported, not copied). The sensitivity `S` is interpolated on
   the same step by the cubic Hermite interpolant with the slopes
   `S' = f_x S + f_theta`; this is exactly `d x_h/d theta` at fixed `t`.
   Differentiating `g(t*, x_h(t*; theta), theta) = 0` gives
   `dt*/dtheta = -(g_x S_h + g_theta)/(g_t + g_x v)` and the event-state
   derivative `S_h + v dt*/dtheta`. Two choices of the time slope `v`, selected
   by `event_derivative`:
   - `"locator"` (default): `v = d x_h/dt (t*)`, the slope of the interpolant.
     This is the exact derivative of the computed `t*` (up to the root
     tolerance of the locator). It differs from the derivative of the exact flow
     by `O(h^3)`, since the time slope of a cubic Hermite interpolant is
     third-order accurate.
   - `"flow"`: `v = f(t*, x_h(t*), theta)`. This is the implicit-function
     derivative of the continuous event equation under the discrete flow
     approximation. It is `O(h^4)` accurate against the exact flow and differs
     from the locator derivative by `O(h^3)`.
   The first version of this module offered only `"flow"` and said the two
   differ at `O(h^4)`; that was wrong (found in review, measured below). The
   record carries `event_derivative` and a `derivative_of` string.
4. **Refusals and limits** [EQ-NUM-ODE-006]. A crossing is refused with
   `NonTransversalEventError` (a `ValueError`) unless `r = g_t + g_x v < 0`
   and `-r > tol max(c, |r_n|, |r_(n+1)|)` with `c = |g_t| + sum |g_x,i v_i|`
   and `r_n`, `r_(n+1)` the grid rates at the ends of the step holding the
   crossing (default `tol = 1e-6`). The scale is local: an earlier version also
   used the average closing rate `g(t_0)/(t* - t_0)`, which refused transversal,
   well-conditioned crossings of a low threshold (review defect D2). Because a
   double root such as `g = (x - 1/2)^2` never reaches `g <= 0` on the grid, a
   second check runs on every step on which `g` stays positive at both ends and
   the rate goes from negative to non-negative: the minimum `m` of the cubic
   Hermite interpolant of `g` (values and rates at both ends) is compared with
   the local band `b = grazing_tolerance max(g_n, g_(n+1))` and the global band
   `B = grazing_tolerance g(t_0)`; `m < -b` raises the new
   `UnresolvedEventError` (two crossings closer than the step, or a graze the
   step cannot resolve; the message says to reduce the step), and
   `m <= max(b, B)` raises `NonTransversalEventError` (a touch). The global band
   was added after a second review: the local band alone is about
   `1e-6 h^2` on a trough step, far below the lift of the discrete minimum by
   the RK4 amplitude loss, and then touches were missed and a later root was
   returned silently. A positive minimum far from zero against both scales is
   not refused (`g = 1.05 + x`, minimum 2.4% of `g(t_0)`: no event). The cost of
   the global band: `g = 1e7 (x + 1) + 1/2` (minimum `2.5e-8` of `g(t_0)`) is
   refused as a touch. The
   stationary points of the cubic are computed with the cancellation-free
   quadratic formula. A non-finite event value at a probe of the locator is
   reported as the event function's. Limits, documented in the module: a touch
   is detected only when the discrete minimum of the step falls inside the
   larger of the two bands, and the amplitude loss of RK4 can lift it above
   (oscillator, `g = 1 + x`, no detection at `h = 0.2` and coarser). A missed
   touch then either ends with `RuntimeError` at `max_steps` (no later root;
   with the default `max_steps` this takes long, so set `max_steps` to the
   expected horizon) or, when `g` has a later crossing, **returns that later
   root as the event** (`g = 1 + x - 1e-9 (t/pi)^20` at `h = 0.2`: `t*` near
   `8.476`, the touch is near `pi`). Use a finer step. Neither threshold is an
   accuracy statement; at the transversality threshold the sensitivity is
   amplified by about `1/tol`.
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
  integrator computes (`"locator"`, default), at third-order accuracy against
  the exact flow, or the fourth-order-accurate continuous-event derivative
  (`"flow"`) when consistency with the located `t*` does not matter. The two
  differ at `O(h^3)`; the tests measure it (below) and the docstrings say it.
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

`tests/test_ode_event_sensitivity.py` (49 tests, AF-08 and further analytic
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
- AF-08 event, `g = x - 1/2`, `event_derivative="flow"`, `h = 0.01`:
  `t* = 0.3465735905812373` against `ln 2 / 2 = 0.34657359027997264`,
  `dt*/dtheta = -0.17328679444899248` against `-ln 2 / 4 =
  -0.17328679513998632`, total event-state derivative `0.0`, rate `-1.0`. Over
  `h = 0.16, 0.08, 0.04, 0.02` the errors of `t*` are `3.38e-5, 1.46e-6,
  8.45e-8, 5.03e-9` (slope 4.23) and of the `"flow"` `dt*/dtheta` `7.47e-5,
  3.39e-6, 1.94e-7, 1.15e-8` (slope 4.21); the test asserts slopes in
  (3.5, 4.8) because the interpolation constant depends on where the event
  falls in its step. The located time and state equal those of
  `integrate_to_event` to `1e-14`.
- The interpolated sensitivity at the event against the exact fixed-time
  derivative `-t exp(-theta t)` at the located `t`: `1.85e-3, 8.0e-5, 3.6e-6,
  2.07e-7, 1.22e-8` for `h = 0.32 ... 0.02` (slope band (3.4, 4.8) asserted
  on the last four). The zero of the total event-state derivative holds by
  algebra for any `S` and is not evidence for it.
- Locator derivative (default). Against an independent complex-step
  derivative of the computed `t*` (`complex_locator_derivative` in the test
  file: its own RK4, cubic Hermite interpolant and complex secant root with
  `theta + 1e-30 i`): the module's `dt*/dtheta` differs by `5.6e-17`, `1.7e-16`
  and `5.6e-17` at `h = 0.2, 0.05, 0.0173` (asserted below `1e-10`; `t*` equal
  to `1e-13`), whereas the `"flow"` value differs by `1.5e-4`, `8.8e-7` and
  `1.7e-8`. The difference between the two modes, worst case over six step sizes
  in `[h, 2h)`, divided by `h^3` is `0.049, 0.079, 0.022, 0.053` for
  `h = 0.08, 0.04, 0.02, 0.01`, and divided by `h^4` it is `0.62, 1.97, 1.08,
  5.35`: it is `O(h^3)` (the test asserts a `h^3` band of (0.005, 0.15) and a
  growth of the `h^4` ratio above 4). The locator derivative's own error
  against `-ln 2 / 4` divided by `h^3` is `0.072, 0.032, 0.047` for
  `h = 0.04, 0.02, 0.01` (band (0.005, 0.15) asserted).
- Detection resolution against integration error (AF-08): over twelve step
  sizes in `[0.05, 0.1)` the error of `t*` divided by `h^4` is at most `0.053`
  (asserted below `0.1`), while the first-grid-point location of
  `integrate_to_event` is off by up to `0.84 h` (asserted above `0.2 h`): the
  event moves through its step and only the locator removes that dependence.
- Refusals. `g = (x - 1/2)^2` (a graze) is refused for steps `0.2, 0.05,
  0.013` with the unresolved-dip error (its interpolated minimum is `-1.8e-4,
  -6.4e-8, -3.4e-9`, negative by the interpolation error). On the constant
  slope flow `x = 1 - theta t` (`theta = 2`, `h = 0.1`) with
  `g = (x - 1/2)^2 + c` the interpolated minimum is exactly `c`: `c = 1e-9,
  -1e-9, 0` give the touch error and `c = -1e-3` the unresolved error. A pair
  of transversal roots inside one step (`x'' = -x`, `g = x + 1 - 1e-3`,
  `h = 0.2`) gives the unresolved error and the message says to reduce the step;
  at `h = 0.05` the first root `t* = pi - acos(0.999)` is accepted. A positive
  minimum far from zero (`g = 1.05 + x`) is not refused (no event,
  `RuntimeError`), whereas `g = 1e7 (x + 1) + 1/2` is refused as a touch. Negative control: `g = x + 1.1 - 0.02 t` on `x'' = -x` dips
  to `0.037` near `pi` and crosses near `9.021`; it is accepted and
  `t*` agrees with bisection to `1e-7` (RK4 error `1.2e-8`) and `dt*/dtheta`
  with the implicit-function value to `1e-6`. A user event gradient with a zero
  or upward rate is refused ("not clearly transversal"). NaN from `g` inside the
  located step names the event function. `g = x^2 - 1/4` (state-dependent
  `g_x`, dual path) gives `ln 2 / 2` and `-ln 2 / 4` to `1e-8` and `2e-6`.
- Slow crossings that the first version refused wrongly are accepted. `x' = -x`,
  `g = x - 1e-8`, `h = 0.05`: `dt*/dtheta = -18.420669958273` against
  `ln(1e-8) = -18.420680743952367` (relative error `-5.9e-7`), rate `-1.0e-8`.
  `x' = -theta (x - a)`, `a = 0.5 - 1e-9`, `h = 0.05`, `"flow"`:
  `-5.00751113062797` against `-t*/theta = -5.007529664596617` (relative error
  `-3.7e-6`), rate `-2.0e-9`.
- Touches. `g = 1 + x` on `x'' = -x` (a touch at `x = -1`) is refused at
  `h = 0.1, 0.07, 0.05, 0.03` (the local band alone missed all four, and
  returned the later root `8.4758` for `g = 1 + x - 1e-9 (t/pi)^20` at
  `h = 0.1` and `0.05`, and `9.1508` for `g = 1 + x - 1e-7 (t/pi)^12` at
  `h = 0.1`; all three are now refused, the second one at `h = 0.05` as an
  unresolved dip). Documented limit: at `h = 0.2` the same `g = 1 + x` ends in
  `RuntimeError` at `max_steps` (tested with 300) and the `-1e-9 (t/pi)^20`
  variant returns a root above `8` (tested). The slow crossings below are
  unaffected, since a monotone `g` has no trough step.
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
  steps); event `4 steps + 1` (`"locator"`) or `4 steps + 2` (`"flow"`).
- Cost: `1000` steps of `x' = -2 x` take `0.0079 s` with `integrate_fixed_step`
  and `0.141 s` with `rk4_state_sensitivity` (mean of 20 runs, one state, one
  parameter, Windows, Python 3.12).
- Argument refusals: `step` zero, negative, infinite, nan; `steps` negative, float,
  bool; empty or non-finite `theta` or `y0`; a non-real entry; a wrong-length
  slope or Jacobian; only one Jacobian; an initial sensitivity of the wrong
  shape; a state that overflows; `g(t_0) <= 0`; no event within `max_steps`
  (`RuntimeError`); `math.exp` on a dual (`AutodiffUnsupportedError`); invalid
  tolerances and `max_steps`.
