# ADR-0373: One gradient-provider protocol for the derivative routes

- Status: Accepted (experimental APIs)
- Date: 2026-12-04

## Context

The library reaches the gradient of a scalar function by routes that return
different things:

- `numerics.GradientEvaluator` (ADR-0065, ADR-0069) returns a tuple
  `(value, gradient)`, keeps the method that ran as mutable state
  (`method`, `requested`, `fallback_reason`) and does not count function
  calls;
- the derivative products of `numerics.autodiff.products` (ADR-0343) return
  a `DerivativeProduct` with a free-text `method` and the counts;
- `rk4_adjoint_gradient` (ADR-0353) and `rk4_event_adjoint_gradient`
  (ADR-0369) return their own records, whose gradient is with respect to the
  parameters of an ODE flow.

A consumer that wants to know which route produced a gradient, whether it is a
derivative of the program that was run or an approximation, and how much work
it cost had to know the route in advance. ADR-0343 listed "a derivative-provider
protocol for `GradientEvaluator`" under *Not provided*. A search of `src` for
`Protocol` in `numerics` found no protocol there. Protocol classes exist
elsewhere: an AST walk over `src` (run for this change, before the new module)
found 65 classes with `Protocol` among their bases, in `core/protocols.py`
(16, `runtime_checkable`), `core/observation_protocols.py` (11, all
`runtime_checkable`), `numerics.linalg` (7, 5 decorated), `uq.surrogates`, `uq.modeling`,
`engineering.reliability`, `engineering.risk`, `engineering.systems`, `stats.conformal` and `engineering.aerospace` (decorated),
`inverse` and `uq` (partly decorated), and in `engineering/cost/maintenance.py`,
`inverse/assimilation/enkf.py`, `measurement`, `stats.processes`, `stats.generative`,
`stats/inference/estimation/fitting.py`, `uq.monte_carlo` and `workflow/study` (not decorated); 46 of the 65 are
`runtime_checkable`. The practice is therefore mixed; this protocol follows the
`core` ones and is `runtime_checkable`.

No source was read for this change. It is infrastructure: no equation is
evaluated, no equation record or reference key was added, and the relative
difference of the cross-check is the classical definition (not read).

## Decision

New module `numerics/gradient_provider.py` (standard library only; experimental
inside a stable package, registered in `MODULE_STABILITY`). Public names
exported from `uncertis.numerics`:

1. **`GradientProvider`**, a `runtime_checkable` `typing.Protocol` like the
   existing ones: a `route` string and `value_and_grad(x) -> GradientResult`.
   The runtime check tests names only.
2. **`GradientResult`**, a frozen dataclass: `value`, `gradient` (the evaluator
   adapter returns `None` when the value is not finite, as the evaluator does;
   the product adapters do not test the value and may return an infinite or NaN
   gradient, and the adjoint routes raise `ValueError` for a non-finite state;
   a consumer tests finiteness itself), `method` (one of
   `GRADIENT_METHODS = ("forward", "reverse", "adjoint", "finite-difference",
   "analytic")`), `exact`, `step`, `function_evaluations`, `backward_sweeps`,
   `requested`, `fallback_reason`, `counts`. `exact` is true for a derivative
   of the program that was run (up to rounding) and, for `"analytic"`, because
   the caller passed a callable as the gradient: that is the caller's claim,
   not checked, and `exact_only` accepts every such callable. An exact result
   has no step and its method is never `"finite-difference"` (validated, and
   `ExactOnlyProvider` also refuses that method whatever `exact` says).
   `exact_note` explains an inexact result that is not a difference rule. The step of an approximation is **declared by the caller**; the
   adapter cannot read the step of a difference rule it did not write, so it
   reports `None` when none was declared. The evaluator label `"autodiff"` is
   reported as `"forward"` (the record of ADR-0065 keeps its own label).
3. **Adapters, not rewrites**: `EvaluatorGradientProvider` (builds a
   `GradientEvaluator` around a counting wrapper of the function that passes
   argument and result through), `ProductGradientProvider` (`"reverse"`: one
   `value_and_vjp` with cotangent `[1.0]`; `"forward"`: one
   `jacobian_vector_product` per unit direction; optional `strict=True` runs
   under `strict_kinks`), `Rk4AdjointProvider` and `Rk4EventAdjointProvider`
   (the point is the parameter vector; the other arguments are fixed at
   construction and passed unchanged). When `vjp_y`, `vjp_theta` or
   `event_gradient` is supplied the adapter reports `exact=False` with a note,
   because the library cannot see whether the supplied derivative is right
   (a `vjp_theta` that was 5 % off was reported exact in the first version);
   `ExactOnlyProvider` then refuses it. This differs on purpose from an analytic
   callable, which is the whole request and so an explicit claim, while a user
   VJP is a component hidden in the options. No existing function, signature,
   result, default or seed stream changed.
4. **Strict policy.** `EvaluatorGradientProvider(..., exact_only=True)`
   refuses an explicit finite-difference option at construction and refuses an
   `"auto"` or `"auto-reverse"` fallback when it happens, before the
   difference work (the difference rule handed to the evaluator is a stand-in
   that raises). At a point where the float value is not finite the evaluator
   does no difference work, so the stand-in never runs; the adapter therefore
   also checks the method after the call (the first version returned an inexact
   result there without refusing). A refusal is per request: the adapter
   discards the evaluator, so the next request starts again in the requested
   mode instead of staying in the evaluator's permanent difference mode; the
   reason quoted always belongs to the point just tried. `ExactOnlyProvider(provider)` wraps any provider and refuses
   an inexact result after the provider has run (the work is done and
   discarded). The refusal is `ApproximateGradientError`, a `ValueError`
   subclass with `route` and `reason` (the fallback reason, for example
   `AutodiffUnsupportedError: ...`, or the method and declared step); it
   pickles. Only the fallback that the evaluator already defines is caught; an
   arbitrary `TypeError` of a function that also fails on floats propagates
   unchanged, as for the evaluator.
5. **`compare_gradients(first, second, points, *, floor=0.0)`** evaluates two
   providers at the same points and returns a `GradientComparison`: the
   relative difference `|a - b| / max(|a|, |b|, floor)` per coordinate and
   point (0 when `a == b`), the largest per coordinate, the worst point and
   coordinate, the methods, the value differences and `agrees(tolerance)`.
   A NaN entry, an infinite entry against a finite one and infinities of
   opposite sign are `inf` (disagreement); infinities of the same sign are
   agreement (0), documented; the entries are scaled before they are
   subtracted, so `1e308` against `-1e308` gives 2. `methods` is reported per
   point. A point where exactly one provider has no gradient is `inf`; a point
   where neither has one is skipped; no compared point at all is an error (a silent
   success would hide a test that compared nothing).

## Consequences

- A consumer can require exact derivatives without knowing the route, and a
  report can state the method that ran, its work and, after a fallback, why.
- The cross-check is a diagnostic: two routes that share a primitive can agree
  and both be wrong. `exact=True` of an analytic gradient is not verified.
- Counts are per request and **do not mean the same thing across routes**. For
  the evaluator they are the calls of the wrapped function (a failed dual
  trial counts; a taped call is one call). For `Rk4AdjointProvider`,
  `function_evaluations` is the plain right-hand-side plus plain cost
  evaluations of the record; the right-hand side is also called on the tape
  inside every vector-Jacobian product (4 per step) and those calls are not
  included (a probe with 4 steps counted 29 plain calls against 44 actual ones);
  `backward_sweeps` is 1, the sweep in time, not the number of tape sweeps.
  `Rk4EventAdjointProvider` counts right-hand-side plus event evaluations and
  leaves out the cost function, which has no counter in its record. Value work
  and gradient work are not reported separately (the roadmap asks for it);
  that is not done.
- **Not unified** (stated as not covered): second derivatives (a Hessian-vector
  product keeps its `DerivativeProduct`), vector-valued functions, the
  implicit-function adjoints of `numerics.implicit.tangent_adjoint`, JAX and
  complex-step routes (none exists in the library), an error estimate for
  finite differences, and the engines (HMC, NUTS, ADVI, MAP, design), which
  still take the options of `GradientEvaluator`; accepting a provider there is
  not done.
- A provider keeps no stale tape: each call records anew.

## Verification evidence

`tests/test_gradient_provider.py` (36 tests). Reference routes: exact
`Fraction` evaluation of the hand-derived gradient of a cubic; the closed form
of the discrete RK4 map for `x' = -theta x` in `Fraction`; the closed-form
event time of a falling body; stored `float.hex` literals of
`value_and_gradient` and `reverse_gradient` on three points (values of
`+ - *` only); a central difference written in the test.

- Every adapter returns the numbers of the route it wraps with `==` (all
  evaluator options on three points; reverse equals `value_and_vjp` with
  weight 1; forward equals one `jacobian_vector_product` per unit direction;
  both adjoint adapters equal their records), and agrees with the Fraction or
  closed-form reference to 1e-14 (polynomial), 1e-12 (RK4 decay, 8 steps),
  1e-8 (falling-body event gradient).
- Counts: forward 1 evaluation 0 sweeps; reverse 1 and 1; central rule 7
  (one value plus six); an `auto` fallback 6 (failed dual trial, float value,
  four rule calls), then 5.
- Strict policy: explicit `finite-difference` refused at construction; an
  `auto` fallback refused with at most 2 function calls and the reason
  `AutodiffUnsupportedError ...`; exact routes unchanged by the flag; the
  wrapper refuses a finite-difference result naming the declared step.
- Cross-check on a gradient with coordinate 1 scaled by 1.01: per-coordinate
  relative differences `(0, 0.00990099, 0)` against the closed form
  `0.01/1.01` to 1e-14; worst coordinate 1.

Commands run at the repository root (base 6edb7b12), Python 3.12 unless
stated:

- `python -m pytest tests/test_gradient_provider.py -q -p no:cacheprovider`:
  36 passed.
- Python 3.11.15: `python -m unittest test_gradient_provider`: 36 passed
  (numpy and scipy are not used by this test).
- `python -m ruff check` and `python -m ruff format` on the module and the
  test, `python -m mypy --strict src/uncertis/numerics/gradient_provider.py`:
  clean.
