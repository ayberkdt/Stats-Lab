# ADR-0647: The slowest rate of a diffusion on a line, proved from both sides

- Status: Accepted
- Date: 2026-12-24
- Builds on: ADR-0619, ADR-0625

## Context

The slowest rate of a diffusion tells how long a simulation has to run and how often a system changes
between two states. `DiffusionGrid.relaxation_rate` estimates it on a grid. The rate can be exponentially
small, and then neither a simulation nor a refined grid shows how wrong an estimate is.

## Decision

1. `relaxation_rate` encloses the rate with intervals and Taylor models. All rounding errors are inside, so
   the result is called proved.
2. The lower bound is a formula of Chen and Wang in the form `inf f' D pi/Q`, where `Q` is an integral of
   `f pi`. The first version used the equivalent condition on `(log f')'` with derivatives of the drift. It
   subtracts numbers of order one to get the rate, so rates below about `1e-13` could not be proved. The
   integral form has only positive terms.
3. The upper bound is the quotient of energy and variance of the same function.
4. The function comes from a numerical solution of the equation for the slowest function, from both ends to
   the bottleneck. The proof does not depend on the quality of this solution.
5. Outside of the interval a function with a constant relative slope is checked with intervals up to
   infinity. If no constant works, the call refuses.
6. An elementary proof of the formula is in the derivations; no theorem has to be taken on trust.

Only one dimension is covered. In several dimensions `rate_bounds` needs a known number for lower
bounds.

## Measurements

- `python -m tools.groups_campaign --part rates`: 60 diffusions with known rates (normal, half normal, box, Jacobi,
  Laguerre, hyperbolic secant): no violation. Relative width `5e-10` in the median, `2e-3` at most, for Jacobi
  processes whose interval stops at 0.999.
- Double well `b = x - x^3` with `D = 0.5`: `0.42294464517` to `0.42294464540`. A matrix in the basis of an
  oscillator with 40 digits gives `0.42294464539776`.
- `D = 0.001`: the rate is `1.19975e-109`, relative width `2e-9`, 7 s.

## Consequences

- The enclosure is as good as the interval: the part of the stationary law outside of it enters the upper
  bound.
- The barrier divided by `D` may be about 600 at most, because `pi` has to fit into the range of doubles.
