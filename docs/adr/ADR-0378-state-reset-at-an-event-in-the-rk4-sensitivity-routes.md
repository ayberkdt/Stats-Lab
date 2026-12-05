# ADR-0378: A state reset at the located event of the RK4 sensitivity routes

- Status: Accepted (experimental API; no change to the output of existing code)
- Date: 2026-12-04

## Context

`numerics.rk4_event_sensitivity` (ADR-0345) differentiates the located event
of the discrete fixed-step RK4 flow in forward mode and
`numerics.rk4_event_adjoint_gradient` (ADR-0369) differentiates a cost at that
event in reverse mode. Both end the run at the event; ADR-0369 states that the
signature has no way to express a reset map. A bouncing ball, a switched
controller or an impact oscillator needs the continuation: at the event the
state jumps, `y+ = R(t*, x-; theta)`, and the flow runs on to a final time `T`
where the cost is evaluated. What was missing is the derivative of that cost
with respect to `theta`, forward and reverse, with the jump of the
sensitivity at the reset.

A search of `src/` and `tests/` at the base commit for `saltation`,
`bouncing` and `restitution` (`git grep -il`) found nothing, and the phrase
"reset map" occurs in `src/` only in the sentence of ADR-0369's module
docstring that says it cannot be expressed. The existing machinery was reused,
not copied: the forward event routine, the checkpointed reverse sweep, the reverse
event sweep and the dual and tape evaluation of ADR-0345 and ADR-0353.

No source was read for this change. The jump terms are derived here
([EQ-NUM-ODE-010]) from the implicit function theorem for the located event and
the chain rule through the reset and the run after it. The saltation matrix of
a hybrid system is a classical object; the relation of the discrete result to
it is stated as classical and was not read.

## Decision

1. **What is differentiated.** The discrete object `J(theta)`:
   (i) the grid states and slopes of the RK4 flow before the event, the first
   step `n` with `g_(n+1) <= 0`, the cubic Hermite interpolant of that step
   and the Illinois root `t*` of `g(t, x_h(t), theta) = 0`, exactly the object
   of `event_derivative="locator"` of [EQ-NUM-ODE-005] and of [EQ-NUM-ODE-009]
   (`t*` taken as the exact root); (ii) `x- = x_h(t*)` and
   `y+ = R(t*, x-, theta)`; (iii) `N` RK4 steps from `(t*, y+)` to the fixed
   final time `T` with the step `(T - t*)/N`; (iv) `J = psi(x(T), theta)`.
   `N` is held fixed: by default `N = max(1, ceil((T - t*)/h))` (the nominal
   step `h` of the run before the reset is not exceeded) or the caller's
   `after_steps`. The step after the reset therefore depends on `t*` and,
   through it, on `theta`, and that dependence is part of the derivative. As
   for ADR-0369 the derivative is that of a smooth function between changes of
   the event step and of `N`; it is not the derivative of the exact hybrid
   flow, from which it differs by the discretisation error.
2. **The run after the reset is written in the time `u = (t - t*)/(T - t*)`.**
   `dx/du = (T - t*) f(t* + u (T - t*), x, theta)` on `[0, 1]`, integrated by
   RK4 with `N` steps of size `1/N`. This is the same method as RK4 with the
   step `(T - t*)/N` (the same floating-point operations only up to rounding,
   so the objective is defined by the scaled form), and it makes `t*` one more
   parameter of an ordinary fixed-step flow with the parameter vector
   `(theta, t*)`. Then `rk4_state_sensitivity` (forward) and
   `rk4_adjoint_gradient` (reverse, with checkpointing) apply to it as they
   are, and the dependence of the step on `t*` needs no new recursion. The
   price is stated in the limits: `f` is evaluated with a dual or tape *time*
   argument after the reset, so a time-dependent `f` must be written with
   `admath`.
3. **Forward mode (derived here).** With `D = dx_h/dtheta` at fixed `t`,
   `v = dx_h/dt` at `t*` and `r = g_t + g_x v`:
   `dt*/dtheta = -(g_x D + g_theta)/r`, `dx-/dtheta = D + v dt*/dtheta`
   (both from `rk4_event_sensitivity`, unchanged). The jump of the sensitivity
   at the reset is
   `Y+ = dy+/dtheta = R_x (D + v dt*/dtheta) + R_t dt*/dtheta + R_theta`,
   with `R_t`, `R_x`, `R_theta` from one dual evaluation of `R` (seeds on `t`,
   `x`, `theta`). The tangent of [EQ-NUM-ODE-004] on the scaled flow with the
   parameters `(theta, t*)` and the initial sensitivity `(Y+, 0)` gives
   `S = (S_theta, S_t)` at `T`, and `dx(T)/dtheta = S_theta + S_t dt*/dtheta`.
   For `J = psi(x(T), theta)`: `psi_x' dx(T)/dtheta + psi_theta`.
4. **Reverse mode (derived here).** The checkpointed sweep of
   `rk4_adjoint_gradient` on the scaled flow with terminal cost `psi` returns
   `J`, the cotangent `lambda+ = dJ/dy+` (its `initial_adjoint`) and the
   partial derivatives `J_theta^post`, `J_t^post` with respect to `theta` and
   `t*` at fixed `y+` (its gradient, `p + 1` entries). One tape sweep of `R`
   with the cotangent `lambda+` gives `R_t' lambda+`, `R_x' lambda+`,
   `R_theta' lambda+`. Define
   `Psi(t, x, theta) = psi(Phi(R(t, x, theta), theta, t), theta)`, the value
   of the whole run after the event as a function of the event point. Its
   partial derivatives are `Psi_x = R_x' lambda+`,
   `Psi_t = R_t' lambda+ + J_t^post` and
   `Psi_theta = R_theta' lambda+ + J_theta^post`. They are exactly what
   [EQ-NUM-ODE-009] takes from a cost `phi`: with `phi = Psi`,
   `dJ/dtheta = (Psi_theta - mu g_theta) + (Psi_x - mu g_x)' D`,
   `mu = (Psi_t + Psi_x' v)/r`, evaluated by the existing reverse sweep through
   the event step and the steps before it. To reuse that sweep without a second
   copy, the body of `rk4_event_adjoint_gradient` was moved, unchanged, into a
   private function `_run_event_adjoint` that takes the cost as a callable
   returning `(J, J_t, J_x, J_theta)`; the public function passes the tape
   gradient of its cost, the reset route passes `Psi` and its partials.
5. **Refusals.** `EventResetError(ValueError)` with the attribute `reason`:
   `"no-event-before-final-time"` (no crossing within the steps that reach `T`,
   or `t* > T` by more than `horizon_margin` steps), `"event-at-final-time"`
   (`|T - t*| <= horizon_margin * h`, default `1e-6`), `"second-event"` (after
   the reset a grid value `g <= 0`, or a dip below the band and back inside one
   step, on the `N` steps to `T`), `"immediate-recrossing"` (the reset state
   has `g <= -band`, or `g <= band` with the rate `g_t + g_x f` not above
   `tol` times its local scale, `band = grazing_tolerance * g(t0)`: a ball
   whose rebound velocity is zero, an identity reset, a reset into the event
   region; a degenerate, sticking reset, not a Zeno sequence) and
   `"step-budget-exhausted"` (`max_steps` ended the search before the natural
   horizon; distinct from `"no-event-before-final-time"`, which means the
   search covered the horizon). The search reports its own failure with a
   dedicated class, `EventNotFoundError` (a `RuntimeError` subclass in
   `ode_event_sensitivity`); only that class is mapped to a refusal, so a
   `RuntimeError`, `NotImplementedError` or `RecursionError` raised by the
   user's cost, event or reset propagates unchanged. A crossing that is not
   transversal and a touch of zero raise the existing
   `NonTransversalEventError`. A real Zeno sequence is refused at its second
   impact as `"second-event"`. The screening of the run after the reset is one
   extra forward pass of `N` steps with the rule of [EQ-NUM-ODE-006]
   (`_screen_step`, unchanged); it is counted (`screening_steps`). The in-step
   dip test is a heuristic: it can miss a dip narrower than the step and can
   refuse a trajectory that never crosses. A reset that puts the state exactly
   on the surface with the flow leaving it, as the ball does (`g(y+) = x-`,
   zero to rounding), is accepted, and so is a reset landing in
   `g in (-band, 0)` with a positive rate (taken as on the surface, leaving
   it): only the position within the band and the sign of the rate decide.
6. **Interface.** `rk4_event_reset_sensitivity(rhs, event, reset, theta, y0, *,
   step, final_time, t0, initial_sensitivity, after_steps, transversality_tolerance,
   grazing_tolerance, horizon_margin, max_steps)` returns
   `EventResetSensitivity` (event time and state, reset state, final state,
   `dt*/dtheta`, `dx-/dtheta`, `dy+/dtheta`, `dx(T)/dtheta`, the step counts
   and evaluation counts). `rk4_event_reset_adjoint_gradient(rhs, event,
   reset, cost, theta, y0, *, ..., checkpoint_interval)` returns
   `EventResetAdjointGradient` (objective, gradient, `dJ/dx_0`, event data,
   the multiplier `mu`, `lambda+`, counts). The search stops at the number of
   steps that reach `T`. Automatic derivatives only: the user Jacobians,
   vector-Jacobian products and event gradients of the other routes are not
   accepted, because the run after the reset is differentiated with `t*` as a
   parameter, which they cannot express.
7. **Gradient-provider adapter (ADR-0373).** `Rk4EventResetAdjointProvider`
   (new, in `numerics/gradient_provider.py`) wraps the reverse route as the
   other adjoint adapters do: `method="adjoint"`, always `exact=True` (there are
   no user derivatives to make it partial), one backward pass in time (two checkpointed segments, after the reset and before the event, plus one tape sweep of the reset map), plain
   right-hand-side plus event evaluations as `function_evaluations`, the
   vector-Jacobian count and the steps before and after the reset in `counts`.
   `ExactOnlyProvider` accepts it, and a refusal of the route propagates
   unchanged. The forward route returns a sensitivity matrix, not a scalar
   gradient, so it has no adapter (the adapters of ADR-0373 wrap routes that
   return a scalar and its gradient).
8. **Not covered.** Several resets (a second event before `T` is refused, not
   computed), a different right-hand side after the reset (a change of mode),
   a reset that changes the state dimension, a cost with a running term after
   the reset or a cost at the event time, adaptive steps, other methods than
   RK4, user Jacobians for the reset route, a derivative at a parameter where
   the event step or `N` changes, the continuous-time hybrid derivative (the
   saltation matrix for the exact flow, quoted in [EQ-NUM-ODE-010] as classical
   and not read) and a time-dependent right-hand side that calls `math` on its
   time argument after the reset.
9. **Stability.** `numerics.ode.event_reset` is registered as experimental in
   `MODULE_STABILITY`.

## Consequences

- A gradient through a reset costs a fixed number of right-hand-side
  evaluations and vector-Jacobian products per step, independent of the number
  of parameters: the reverse route's counts are those of ADR-0369 for the steps
  before the event, those of [EQ-NUM-ODE-007] and [EQ-NUM-ODE-008] for the `N`
  steps after the reset, plus the screening pass (`N` forward steps) and one
  tape sweep of `R`. A test adds five unused parameters and the counts do not
  change.
- The derivative of the discrete object differs from the derivative of the
  exact hybrid flow by the discretisation error. For a ball with linear drag
  (closed form with exponentials; `e = 0.8`, `g = 9.81`, `c = 0.5`, `h_0 = 2`,
  `T = 1.2`) the error of `J` is fourth order and the error of the gradient is
  third order, with a constant that oscillates with the fraction of the step at
  which `t*` falls (the time slope of the cubic limits the gradient). A
  least-squares slope over a few steps mixes the two and is not quoted. Over
  nine steps from `0.1` to `0.00625`: `err_J / h^4` lies in `[4.4e-3, 1.2e-2]`,
  `err_grad / h^3` in `[5.5e-4, 6.3e-3]`, and `err_grad / h^4` grows (`0.063`
  to `0.26`). The test pins the bounded ratios. These are measured on one
  parameter set and are no claim for other problems.
- The reverse event sweep of ADR-0369 is now two functions (a public wrapper and
  `_run_event_adjoint`); its results, counts and messages are unchanged
  (see below).

## No behaviour change

The only edits to existing code are the move of the body of
`rk4_event_adjoint_gradient` into `_run_event_adjoint` (with the cost as a
callable), new exports and docstring sentences in `numerics/__init__.py`,
`numerics/ode_event_adjoint.py` and `numerics/ode_event_sensitivity.py`, one
new adapter class in `numerics/gradient_provider.py`, and one entry in
`MODULE_STABILITY`. Existing public signatures, defaults, numerical output,
counts and messages are unchanged:

- A script dumped the hexadecimal form of every float of
  `rk4_event_sensitivity` (both derivative modes), `rk4_event_adjoint_gradient`
  (checkpoint intervals 1 and 3) and `rk4_adjoint_gradient` on an
  arithmetic-only model, with the integer counts. It was run at the base commit
  before any edit and again after the change: `cmp` of the two JSON files
  reports no difference.
- The committed test freezes five SHA-256 digests of the same dumps (stored
  literals, no `git show`).

## Verification evidence

Commands run at the repository root (base 88d0ac61) with
`PYTHONPATH="src;tests"`.

- `python -m unittest test_ode_event_reset`: 40 tests, OK under Python 3.12.1
  (about 4 s, plus about 10 s of import) and under Python 3.11.15.
- What the tests assert, with independent expected values:
  - the exact bouncing ball (`x'' = -g`, `theta = (e, g, h0)`, the initial
    height through `initial_sensitivity`): RK4 and the Hermite cubic reproduce
    a quadratic, so the discrete object is the exact one and there is no
    discretisation error. `t*`, the rebound velocity, `x(T)`, `v(T)`, the
    three components of `dt*/dtheta`, of `dy+/dtheta` and of `dx(T)/dtheta`
    equal a complex-step derivative of the closed form `x(T) = e g t1 s - g
    s^2/2` (`t1 = sqrt(2 h0/g)`, `s = T - t1`) to a relative `1e-11` (state and
    event time `1e-12` and `1e-13`); the
    reverse gradient of a terminal cost equals the closed-form chain rule to
    `1e-11`; `dx(T)/dh0` equals the hand-written saltation expression
    `-e + (1 + e) s/t*`; the `g`-component equals a hand-written derivative that
    includes the dependence of the step `(T - t*)/N` on `t*`;
  - a forced pendulum with an event `x - 0.2 + 0.05 t` and a reset
    `(x + 0.1 e, -e x' + 0.05 t)` that depend on `t` and `theta`, four
    parameters, `h = 0.05`, `T = 2.8`: the forward sensitivities and the
    reverse gradient equal a complex-step derivative of an independent
    implementation of the whole discrete object (own RK4, own Hermite cubic,
    real bisection and complex Newton root with a fixed real slope, own
    post-reset RK4 with the step `(T - t*)/N`) to a relative `1e-13`, also for
    a start time `t0 != 0`; the two modes agree to `1e-13`; both agree with
    central differences of the discrete objective built from
    `integrate_to_event` to a relative `1e-9` (the measured error of the
    central difference with a step `1e-5`, with margin);
  - checkpoint intervals 2, 3, 7, 40 and 500 give a bit-identical gradient,
    objective and `dJ/dx_0`, with the recomputation counted; extra unused
    parameters leave the evaluation counts unchanged and the extra gradient
    entries exactly zero;
  - the ball with linear drag against the exact flow, with the error ladder of
    Consequences, `err_J / h^4` and `err_grad / h^3` bounded over nine steps
    and `err_grad / h^4` growing;
  - the refusals of Decision 5 with their reason (second impact at two final
    times, a second crossing on the pendulum, no event before `T` and an event
    function that never crosses, an event at `T` to within `1e-9` on either
    side and with a larger margin, zero restitution, the identity reset, a reset
    into the event region, a tiny rebound refused as a second impact, a touch
    of zero, 15 invalid argument sets, a reset of the wrong length, type or
    value, `g(t0) <= 0`, a `math` call on the time after the reset); a touch
    after the reset (refused by default, `NonTransversalEventError` with a
    wide band), a dip inside one step that the screen refuses and a bump it
    accepts (the heuristic of Decision 5), a Zeno sequence refused at its second
    impact, a reset in `(-band, 0)` with a positive rate accepted, a search cut
    by `max_steps` (`"step-budget-exhausted"`, ball with `max_steps = 5`,
    `T = 1.5`), and a `RuntimeError`, `NotImplementedError` and
    `RecursionError` from a user cost, event and reset propagating unchanged;
  - the adapter equals the function, is exact, counts, and passes the strict
    wrapper;
  - digests of the existing routes (no change), among them the user-derivative
    branches, taken from arithmetic-only models on the base commit and stored
    as literals (no digest of a libm-derived float).
- Mutation checks (ten mutants of the new module, each caught): with the term
  `S_t dt*/dtheta` removed from the forward result 7 tests fail; with
  `R_t dt*/dtheta` removed from the jump 2; with `R_x dx-/dtheta` removed from
  the jump 7; with `J_t^post` removed from the reverse partial 7; with the `R_t`
  pull-back removed 4; with the `R_theta` pull-back removed 7; with the `R_x`
  pull-back replaced by `lambda+` 7; with the step-budget reason ignored 1; with
  the search failure caught as any `RuntimeError` 1 (an error); with the
  second-event screening disabled 5.
- `python -m unittest test_ode_event_reset test_ode_event_adjoint
  test_ode_event_sensitivity test_ode_adjoint test_gradient_provider`: 194
  tests, OK under Python 3.12 and under Python 3.11.15.
- `python -m pytest tests/test_ode_event_reset.py
  tests/test_documentation_contract.py tests/test_architecture.py
  tests/test_stability.py tests/test_ode_event_adjoint.py
  tests/test_ode_event_sensitivity.py tests/test_ode_adjoint.py
  tests/test_gradient_provider.py tests/test_api_reference.py
  tests/test_math_reference.py -q -p no:cacheprovider`: 218 passed, 7719
  subtests passed (Python 3.12), after `python tools/generate_api_reference.py`,
  `python tools/generate_api_signatures.py` and
  `python tools/generate_math_reference.py` (the page `numerics.md` changed in
  content; the others differed only in line endings and were restored). The
  oracle registry needed no entry (the new test reads no stored data file).
- `python -m ruff check` and `python -m ruff format --check` on the new module,
  the new test and the edited Python files; `python -m mypy --strict
  src/uncertis/numerics/ode/event_reset.py
  src/uncertis/numerics/ode/event_adjoint.py
  src/uncertis/numerics/gradient_provider.py`: no issues found in 3 source
  files.
