# ADR-0462: Acceptance of the event sensitivity routes against closed forms

- Status: Accepted (one new test module; no source file changes)
- Date: 2026-12-05

## Context

Document 08 of the mathematical-infrastructure specification asks for the
event time, the event state and the jump terms at an event to be
differentiated, with the event equation `g(t, x, theta) = 0` and the
transversal condition `g_t + g_x f != 0`, and for no derivative at an
unresolved or grazing event. The progress ledger marked MR-08-03 `proposed`
and MR-08-02 `partial` with events and resets "not covered", while four
routes exist in `uncertis.numerics.ode` (ADR-0345, ADR-0369, ADR-0378):
`rk4_event_sensitivity` (forward), `rk4_event_adjoint_gradient` (reverse),
`rk4_event_reset_sensitivity` and `rk4_event_reset_adjoint_gradient` (forward
and reverse through one reset map). Their own tests (`test_ode_event_sensitivity`,
`test_ode_event_adjoint`, `test_ode_event_reset`) compare the routes with a
complex-step derivative of an independent implementation of the same discrete
object, with central differences and with the closed form of a bouncing ball
by complex step.

This record adds an acceptance suite that does not use a numerical
derivative at all: every expected value is a hand-derived closed form,
evaluated in exact `Fraction` arithmetic where the impact time is rational.

## Decision

1. **Tests only.** `tests/test_event_sensitivity_acceptance.py` (27 tests,
   under a second). The audit found no defect in `event_sensitivity.py`,
   `event_adjoint.py` or `event_reset.py`, so none of them changes.
2. **Falling body with restitution** (`theta = (e, g, h0)`, state `(height,
   velocity)`, event the height, reset `v+ = -e v-`). Derived here: `t1 =
   sqrt(2 h0 / g)`, `dt1/dh0 = 1/(g t1)`, `dt1/dg = -t1/(2 g)`, `dt1/de = 0`;
   after the reset `x(T) = e g t1 s - g s^2/2`, `v(T) = e g t1 - g s`, `s = T -
   t1`; the derivatives follow by the chain rule through `t1`. With `e = 3/4`,
   `g = 8`, `h0 = 1` the impact time is `1/2` and `dt*/dtheta = (0, -1/32,
   1/4)` exactly. The flow is a quadratic, which RK4 and the cubic Hermite
   locator reproduce, so the discrete object has no discretisation error and
   the tolerance is rounding (1e-11 to 1e-13). Checked: the event time and its
   sensitivity in both derivative modes; the event rate `-g t1`; the event
   state sensitivity; the reverse gradient of the costs `t*` and `v(t*)`
   (with the multiplier `1/r`); the forward `dx(T)/dtheta`, `dv(T)/dtheta`
   and the jump of the sensitivity at the reset (`dv+/dtheta = (g t1, e t1/2,
   e/t1)`, the saltation) for six steps, among them a step that divides
   `t*` and two that put the impact in the first step; the reverse gradient
   of `x(T)` and `v(T)`, the cotangent after the reset `(1, s)` and the
   event multiplier `mu = (1 + e)(v- + g s)/r`; an irrational impact time;
   refusal of a second impact.
3. **Linear decay with a threshold** (`x' = -k x`, `g = x - c`, `theta = (k,
   c, x0)`). `t* = ln(x0/c)/k`, `dt*/dtheta = (-t*/k, -1/(k c), 1/(k x0))`.
   Not exact (RK4 and the Hermite cubic are approximations): the error is
   asserted to fall at each of the halvings `0.05 -> 0.025 -> 0.0125` by a
   factor above 4 for the locator derivative and above 12 for the flow
   derivative (measured: 5.4 and 7.8 for the locator, 17.8 and 19.3 for the
   flow; orders 3 and 4 would give 8 and 16). The first halvings from
   `h = 0.2` are pre-asymptotic and the locator error is not monotone step
   by step, it depends on the position of the crossing in its step, so the
   orders themselves are not asserted. The flow derivative is more
   accurate than the locator derivative at `h = 0.1`. The reverse gradient of
   `t*`. A reset to a level `r` above `c` with the forward and reverse
   gradients of `x(T) = r exp(-k (T - t*))` against the hand-derived
   derivative to 1e-4 at `h = 0.005`, and forward equal to reverse to 1e-10.
4. **Transversality threshold** on `x' = -1`, `g = x - c + s t` where `g_t +
   g_x f = -eps`, `eps = 1 - s`. The rule of [EQ-NUM-ODE-006] (`-rate >
   tol * (|g_t| + |g_x f|)` with the larger of that and the rates at the
   step ends) refuses iff `tol >= eps/(2 - eps)`. The flow is linear, so the
   closed form `t* = (x0 - c)/eps`, `dt*/ds = (x0 - c)/eps^2` is exact. The
   tests accept at 0.99 times the edge and refuse at 1.01 times it, in both
   the forward and the reverse route, and show that the accepted derivative is
   `1/eps^2` (about 1e4 for `eps = 0.01`): the threshold is a refusal rule and
   not an accuracy statement. With `s = 1` the rate is exactly zero, `g` is
   constant and no event exists (`EventNotFoundError`).
5. **Grazing.** A body thrown up with an apex at the threshold (`g = c - x`):
   the exact touch is refused (`NonTransversalEventError`) by all four routes
   and for steps 0.01, 0.02, 0.0625; a dip of 1e-3 inside one step of 1.0 is
   `UnresolvedEventError`; an apex 1e-3 short of the threshold is a miss
   (`EventNotFoundError` within `max_steps`); a crossing with overshoot 1e-9
   and the step 0.01 is resolved by the grid, so it is an event, with the
   derivative `1/x'(t*) = 1/sqrt(2 G d)` (about 8e3, closed form), and
   `transversality_tolerance=0.01` refuses it. A deep crossing has `dt*/dc =
   1/x'(t*)` to 1e-11.

## Consequences

- Facts about the routes that the suite establishes and the documentation
  should state: the transversality threshold is relative (to the local scale
  of the rate), default 1e-6, refuses by `NonTransversalEventError`; the
  accepted derivative of a near-grazing crossing is large and correct, and
  the only label of it is `event_rate` (a result does not carry a flag); a
  crossing the grid does not resolve is refused only when its interpolated
  dip is clear of the band; an apex short of the threshold is not an event.
- `EventNotFoundError` is not exported from `uncertis.numerics` (the other
  event errors are); the suite imports it from the module. Exporting it is an
  API change and is left to the integrator.
- Not covered: several events, a change of mode after the reset, adaptive
  steps (differentiating the controller), implicit or stiff integrators, and
  a reset whose cost has a running term. MR-08-02 keeps "adaptive mesh" as it
  was.

## Verification evidence

Commands run at the repository root (base 25052f56):

- `python -m unittest tests.test_event_sensitivity_acceptance` under Python
  3.12 and under 3.11 (uv): 27 tests, OK.
- Negative controls, kept out of the commit: flipping the sign of the event
  time derivative in `_locate` fails 21 of the 27 tests; multiplying the
  transversality tolerance by 10 makes 3 tests error.
- The existing event modules (`test_ode_event_sensitivity`,
  `test_ode_event_adjoint`, `test_ode_event_reset`, `test_gradient_provider`)
  and the contract tests listed in the notes run unchanged.
