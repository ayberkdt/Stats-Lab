# ADR-0481: Quadrature, Gauss rules, eigenvalues and ODE steps that report what they saw

- Status: Accepted
- Date: 2026-12-07

## Context

The second pass of the numerical audit probed quadrature, the Gauss rules,
the symmetric eigenvalue routine, the smoothing spline and the ordinary
differential equation steppers. Each finding below was reproduced on the
previous code before any change and has a test that fails on it. Severity
follows the assurance programme: P0 is a wrong answer reported as success,
P1 a wrong answer or a false refusal in ordinary use, P2 a loss of accuracy
or a misleading report, P3 a malformed-input or documentation matter.

1. **Adaptive quadrature and a peak between the nodes (P0).**
   `numerics.quadrature.integrate` of `exp(-((x - 0.3)/1e-4)^2)` over
   `[0, 1]` returned value 0, error estimate 0 and `converged=True` with all
   three methods; the integral is `1.77e-4`. The same happened for a
   Gaussian bump at `1e4` on `[0, inf)` and at `1e3` on the real line
   (exact `1.7725`). In a sweep of six widths, six centres and three
   methods, 31 of 108 runs were wrong with `converged=True`.
2. **Very long finite intervals (P1).** `integrate(exp(-x), 0, 1e308)`
   returned 0 with `converged=True`: the double-exponential rule raised,
   and Gauss-Kronrod alone saw only zeros.
3. **`method="auto"` preferring a meaningless value (P2).** For
   `log(1 - x)` on `[0, 1]` with a sentinel of `-1e300` at the endpoint,
   `auto` returned `-5.5e283` although Gauss-Kronrod had `-1` with an
   estimate of `8.6e-11`. The run was flagged unconverged, but the value
   was useless.
4. **Gauss-Hermite weights (P2).** `uq.modeling.gauss_hermite` documents
   orders 1 to 80 and exactness to degree `2n - 1`. The largest relative
   weight error against 60-digit references was `2.1e-12` at order 12,
   `1.1e-5` at 30, `0.144` at 40, `8.2e4` at 50 and `3.6e30` at 80;
   `E[Z^78]` at order 40 was wrong by `1.1e-5`. The weights came from
   squared eigenvector components of a rotation solver, which has absolute
   accuracy only.
5. **`numerics.linalg.symmetric_eigen` at extreme scale (P2).** For
   `[[2, 1], [1, 2]] s` the eigenvalues divided by `s` were `[2, 2]` at
   `s <= 1e-170` (exact `[1, 3]`), and the routine raised `OverflowError`
   at `s >= 1e154`.
6. **`fit_smoothing_spline` on exactly linear data (P2).** Noise-free
   `y = 2x + 1` raised "the smoothing criterion is not finite on the
   search grid" with REML and returned an interpolating fit with ten
   effective degrees of freedom and zero scale with GCV.
7. **Private Gauss-Legendre builders (P3).** Two private builders returned
   an empty rule for order 0 or -1 and a one-node rule for `True`.
8. **`parseval_residual` at extreme scale (P3).** A raw `OverflowError`
   at scale `1e300`; at `1e-160` and `1e-300` the energy underflowed and
   the returned residual of 0 proved nothing.
9. **`integrate_to_event` skipping an event (P1).** With `g = 0.5 +
   sin(20 t)` and a step of 0.3 the routine returned `t = 0.4974`; the
   first zero is at `0.18326`. Two zeros lie inside the first step, and
   only the sign at grid points was tested.
10. **Time that does not advance (P2).** `integrate_fixed_step` from
    `t0 = 1e16` with a step of 1 returned the times `1e16, 1e16,
    1.0000000000000002e16, ...`: a time-dependent right-hand side would be
    evaluated at the wrong times. `adaptive_integrate` from `t0 = 1e15`
    over a span of 5 failed with "step 5.0 fell below the minimum 14.2",
    which names a step-size failure that did not happen.
11. **Adaptive tolerances (P2).** With the default `atol = 1e-9` a state of
    size `1e-150` decaying as `exp(-t)` came back as `0.2772` times its
    start at `t = 5` (exact `0.0067379`) with nothing to say so;
    `rtol = atol = 1` on a harmonic oscillator returned `(2.4e5, 1.4e5)`
    as a solution.
12. **Adaptive error handling (P3).** An `OverflowError` raised by the
    right-hand side in a trial step, and tolerances of `1e-300`, escaped as
    raw `OverflowError`; a right-hand side of the wrong length was reported
    as a step that "fell below the minimum".

## Decision

1. **Quadrature results say how much of the integrand they saw.**
   `IntegrationResult` gains the field `nonzero_samples`, the number of
   evaluations whose value was not exactly zero. `converged` now requires a strictly positive
   error target `max(abs_tol, rel_tol |value|)`: with `abs_tol = 0`, a run
   whose samples are all zero has a target of zero and is not converged.
   With `abs_tol > 0` the caller has stated an absolute scale and the run
   stays converged; `nonzero_samples == 0` is then the evidence to read.
   No rule can detect a peak narrower than its node spacing, and the
   docstrings say so and name the tools: the new field, splitting the
   range at known features, an absolute tolerance. The subdivision rules
   themselves are unchanged; a first attempt that changed the
   Gauss-Kronrod loop condition certified a half-seen peak and was
   withdrawn.
2. **`auto` prefers the double-exponential value over a converged
   Gauss-Kronrod value only when that value has a significant digit**
   (`error_estimate < |value|`); otherwise the result with the smaller
   miss is returned.
3. **Gauss-Hermite nodes and weights by Newton polishing.** The
   eigenvalue step supplies starting nodes; each is polished by Newton's
   iteration on the orthonormal three-term recurrence, and the weight is
   the Christoffel number from the recurrence at the polished node
   ([EQ-MOD-GH-001] stays the definition). Nodes are symmetrised
   exactly. The order stays capped at 80. The two private Gauss-Legendre
   builders refuse an order that is not a positive integer.
4. **`symmetric_eigen` rescales by an exact power of two** when the
   largest entry lies outside a wide ordinary range, and scales the
   eigenvalues back; ordinary matrices take the previous path and are
   bit-identical. An eigenvalue that is not representable after scaling
   back is a `ValueError`. The scale helper has one definition, in
   `numerics.linalg.dense`, shared with the singular value routine.
   `parseval_residual` computes the relative residual on rescaled data and
   refuses, with a `ValueError`, energies that are not normal doubles.
5. **The smoothing spline has a straight-line limit.** Data that a
   straight line (or a constant) fits to rounding return that line with
   two effective degrees of freedom, a scale of zero and an infinite
   smoothing parameter, for REML and GCV. Data outside `[2^-100, 2^100]`
   are rescaled by an exact power of two, and a result that cannot be
   expressed in the units of the data is a `ValueError`.
6. **`integrate_to_event` screens each step.** The new argument
   `event_samples` (default 3) evaluates `g` on the step's own Hermite
   interpolant at that many interior points; a non-positive value inside
   a step whose end value is positive raises `UnresolvedEventError`, the
   error `rk4_event_sensitivity` already used, now defined once in
   `numerics.ode.fixed_step`. `event_samples=0` restores the previous
   behaviour. A crossing pair narrower than the sample spacing can still
   be missed, and the docstring says so.
7. **A step must advance the time.** `integrate_fixed_step` and
   `integrate_to_event` raise `ValueError` when `t0 + k h` equals the
   previous grid time. `adaptive_integrate` raises `AdaptiveStepError`
   with the actual cause when the interval spans fewer than 64
   representable times (the default minimum step), and suggests shifting
   the time origin.
8. **Adaptive tolerances and errors.** `rtol >= 1` is refused.
   `AdaptiveSolution.unresolved_components` lists the components whose
   largest magnitude never exceeded `atol`: no relative accuracy was
   requested for them. The weighted error norm no longer overflows. An
   `ArithmeticError` or `ValueError` raised by the right-hand side in a
   trial stage rejects that trial, as a non-finite value already did; if
   the step size is exhausted, the `AdaptiveStepError` is chained to the
   original exception. A right-hand side of the wrong length is a
   `ValueError` that names the two lengths.

## Consequences

- New result fields: `IntegrationResult.nonzero_samples` (required,
  appended) and `AdaptiveSolution.unresolved_components` (appended, empty
  by default). New argument: `integrate_to_event(event_samples=3)`.
  `UnresolvedEventError` is importable from `numerics.ode.fixed_step` as
  well as from its previous module.
- Changed results: an all-zero quadrature run with `abs_tol = 0` reports
  `converged=False` where it reported `True`; this includes integrands
  that are identically zero. Gauss-Hermite weights change in every order
  (by rounding for small orders, by many digits above order 30), and so
  does every quantity computed from them. `integrate_to_event` raises on
  steps it used to accept when the event function dips below zero and
  returns inside one step; the cost is `event_samples` extra evaluations
  of `g` per step.
- New refusals: a fixed step that does not advance the time; `rtol >= 1`;
  a Gauss-Legendre order below one in the private builders; an eigenvalue
  or a Parseval energy that is not representable.
- Not changed, and recorded as open: a fixed step beyond the stability
  limit of an explicit method still returns a finite wrong value (the
  docstring warns, nothing detects it); the adaptive controller bounds
  local error only, which the result's docstring now states;
  `numerics.tanh_sinh` can report `converged=True` when nodes were
  skipped and the true error exceeds the estimate; a component listed in
  `unresolved_components` is reported by the field only, with no warning.

## Verification

References are closed forms or mpmath at 50 digits or more; the test
modules that need mpmath are skipped when it is not installed.

| Check | Before | After |
|---|---|---|
| Narrow peak, width `1e-4`, three methods | value 0, estimate 0, `converged=True` | value 0, `converged=False`, `nonzero_samples=0` |
| Bump at `1e4` on `[0, inf)`; `exp(-x)` on `[0, 1e308]` | `converged=True` at 0 | `converged=False` |
| `log(1 - x)` with an endpoint sentinel, `auto` | `-5.5e283` | `-0.999999999999803`, not converged |
| Gauss-Hermite largest relative weight error, orders 40, 50, 80 | `0.144`, `8.2e4`, `3.6e30` | `1.1e-14`, `1.3e-14`, `3.5e-14` |
| `E[Z^78]` at order 40 | `1.1e-5` | `4.0e-16` |
| Eigenvalues of `[[2, 1], [1, 2]] s` over `s`, `s = 1e-200` to `1e200` | `[2, 2]` at `s <= 1e-170`; `OverflowError` at `s >= 1e154` | `[1, 3]` within `4e-16` |
| Spline on an exact line | `ValueError` (REML); 10 effective degrees of freedom (GCV) | the line; 2 effective degrees of freedom; scale 0 |
| Event with two zeros inside the first step | `t = 0.4974` | `UnresolvedEventError`; `t = 0.1832595714594046` with a step of 0.01 |
| Fixed step of 1 from `t0 = 1e16` | times repeat | `ValueError` |
| Adaptive, `t0 = 1e15`, span 5 | "step 5.0 fell below the minimum 14.2" | `AdaptiveStepError` naming the 64 representable times |
| Adaptive, `rtol = atol = 1` | `(2.4e5, 1.4e5)` | `ValueError` |
| Adaptive, state `1e-150`, default `atol` | `0.2772` unflagged | `0.2772` with `unresolved_components = (0,)` |
| Right-hand side that overflows; of the wrong length | raw `OverflowError`; "fell below the minimum" | `AdaptiveStepError`; `ValueError` naming the lengths |

Ordinary inputs are bit-identical where the decision says so: the
eigenvalue routine on matrices of ordinary scale, the spline on 120
seeded fits, and the fixed-step integrators on grids that advance.

## References

- [REF-PIESSENS-QUADPACK-1983] and [REF-TAKAHASI-MORI-1974] for the two
  quadrature rules; neither claims detection of features below the node
  spacing.
- [REF-GOLUB-WELSCH-1969] for nodes from the Jacobi matrix and weights as
  Christoffel numbers of the three-term recurrence.
- [REF-HAIRER-NORSETT-WANNER-1993, Section II.4] for local error control
  in embedded pairs and its relation to the global error.
- ADR-0479 for the first pass of the same audit.
