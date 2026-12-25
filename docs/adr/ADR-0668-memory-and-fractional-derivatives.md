# ADR-0668: Memory, derivatives of any order, and memory as states

- Status: Accepted
- Date: 2026-12-25
- Builds on: ADR-0652, ADR-0653

## Context

Rubber, viscoelastic damping layers and slow diffusion answer with a power of the time and not with an exponential. The usual
description is a derivative of fractional order. The request was explicit that such mathematics should be added only with a use inside this
library, and that the meaning of the starting values must be explained. `solve_volterra` covered single linear equations with a
kernel that is infinite at its end; there were no systems, no nonlinear equations, no function of Mittag-Leffler and no connection to
the linear systems with their bounds.

## Decision

1. `memory_states` turns an integral of fractional order into ordinary states with a bound of the error in a band. This is the main
   point of the decision: systems with memory become ordinary linear systems, and balanced truncation, noise and control apply.
2. `with_memory` attaches such a memory to a `LinearSystem`.
3. `solve_fractional` solves nonlinear systems in which every component has its own order up to one. Larger orders and terms `D^a x` are
   written with further components, so no special cases are needed. Times at which a load jumps are named with `switches`. A jump
   that is not named is refused in most cases, because the solutions do not settle.
4. `mittag_leffler` for real and complex arguments, `fractional_integral`, `fractional_derivative` and `sampled_derivative` complete the set. The
   derivative needs no derivative of the function. The derivative of samples also says how much it amplifies noise.
5. `kind` names the derivative wherever the difference matters. Equations with the derivative of Riemann and Liouville are not solved,
   because their starting value is not a value of the solution.

## Measurements

- `mittag_leffler`: 1803 random orders, second parameters and complex arguments against a reference of 45 digits. The median of the relative error was
  `1.4e-16`; one value exceeded the target `1e-12` with `3.7e-12`, at an argument where the function itself changes by that much when the last digit of the
  argument changes. A call takes about 0.4 ms.
- `solve_fractional`: 100 problems with known solutions (linear systems with complex rates, a nonlinear equation, two components with different
  orders, loads that are applied and taken away). The largest error was `5.5e-9`, the target `1e-8`. In 96 cases the estimate was
  above the error, in the other four at most 3 % below. The nonlinear equation of the literature contains the root of `t^a`, for which
  the first piece is not made; it needs up to 256 pieces, and with the tolerance `1e-9` it is refused for some orders.
- A relaxation of order 1/2 over two time constants takes 0.02 seconds for an error of `1e-11`. The predictor and corrector of 2002 needs
  3200 steps and 0.9 seconds for `5e-7`.
- `memory_states`: 100 random orders, bands and accuracies. The bound held in all cases and was at most 1.23 times the error. Five decades
  take 12, 20 and 30 states for `1e-2`, `1e-4` and `1e-6`.
- 100 masses on springs with memory: the small models of 5 to 14 states stayed within the sum of all bounds.

## Consequences

- The error of `solve_fractional` is an estimate. The bound of `memory_states` holds for the memory; that of a system follows from the
  gain of its loop.
- Very stiff equations need many pieces of the same length. With 256 pieces and a loss of digits below the tolerance the call fails and says so.
- Fractional derivatives in space, orders that change with time and equations driven by fractional noise are not covered.
