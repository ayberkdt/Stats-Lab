# ADR-0617: Every differentiation has its own level

- Status: Accepted
- Date: 2026-12-22
- Closes: ADR-0479 finding C17

## Context

A derivative inside a differentiated function used the same perturbation as the
outer one. `d/dx [x d/dy (x + y)]` at `x = 1` gave 2 and not 1. An inner call at
the outer variable was refused.

## Decision

1. Every call takes a new `order` for its seeds from a counter. An inner call
   starts later and gets the larger order, so the outer variable is a constant
   for it.
2. The evaluation point may be a dual of the enclosing call, and the result then
   is one too.
3. The order of a dual that the *function* builds is that of the running call.
   The first version of this change gave such a dual order one. A primitive with
   a derivative written by hand, `Dual(f(x.value), [slope * t for t in
   x.tangent])`, then lost its slope without a message: 6.0 became 0.0. The
   drivers now record which call is running.
4. Inside a nested derivative more than one call is running. The constructor does
   not guess: it raises and asks for `order=x.order`.
5. The library code that built seeds itself (ODE events and resets,
   derivative-based sensitivity, model-based reliability, flow matching) uses
   the shared seeds.

## Consequences

- Forward mode can be nested to any depth, with gradients, Jacobians and
  Hessians at every level.
- Mixing a reverse tape with an enclosing level is refused as before. It is not
  implemented.
- A call costs a few microseconds more, which matters only for functions of a
  few operations.
- A primitive written by hand and evaluated in a thread that the function starts
  itself needs `order=x.order`. Without it a result that is the primitive itself
  is refused. If it is first combined with another dual, its slope is lost, which
  is why the argument is documented.

## Verification

- `tests/test_nested_derivatives.py`: values worked out by hand for nested
  derivatives, gradients, Jacobians and Hessians, a Newton iteration inside a
  derivative, primitives in every driver, threads, and the refusals.
