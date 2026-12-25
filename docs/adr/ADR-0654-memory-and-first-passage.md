# ADR-0654: Equations with a memory and first passage times

- Status: Accepted
- Date: 2026-12-25
- Builds on: ADR-0653, ADR-0625

## Context

Creep of materials, heat flow into a wall and equations with derivatives of fractional order lead to integrals of
the past with a kernel that is infinite at the present. The time at which a drifting quantity first reaches a
limit leads to the same kind of equation. `dynamics.stochastic` solves exit problems on a grid with a rate that
decides the accuracy; `stats.processes` had the law only for finite chains.

## Decision

1. `solve_volterra` takes the power of the distance as a separate argument and uses a Gauss rule with this weight.
   A second argument grades the variable, so that roots at the start become polynomials.
2. The unknown is one polynomial on the whole interval. Methods with steps are simpler, but have a fixed order.
3. There is no separate function for equations of fractional order. They are equations of Volterra, and the guide
   shows how the initial condition enters for the two usual definitions of the derivative.
4. `first_passage` solves the equation of Buonocore, Nobile and Ricciardi for Brownian motion with drift and for
   processes of Ornstein and Uhlenbeck. The limit is any smooth function of time.
5. The code solves for the density divided by an envelope with the factor `exp(-c/t)`. The first version solved
   for the density. For the line with a known law it had an error of `3e-7`, the new one has `3e-15`, and densities
   of `1e-200` keep their digits.

## Measurements

- Equation of Abel with 32 nodes: error `4e-15`. Relaxation of the order 1/3 and 2/3: below `1e-11` against the series.
- Without the grading the same equation has an error above `1e-5`, and the estimate shows it.
- First passage, limit of Daniels: error `4e-7` with 40 nodes, `4e-9` with 60, `8e-13` with 90 (0.5 s).
- Process of Ornstein and Uhlenbeck with a moving limit: `2e-12` against a change of time that turns it into a
  Brownian motion.

## Consequences

- Nonlinear equations are not covered.
- A horizon much longer than the usual time of the passage needs more nodes.
- The error is an estimate from two resolutions. In all checks it was larger than the error.
- Other diffusions are left to `dynamics.stochastic`.
