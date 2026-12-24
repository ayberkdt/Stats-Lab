# ADR-0649: Carleman linearization with a bound from one scalar equation

- Status: Accepted
- Date: 2026-12-24
- Builds on: ADR-0644

## Context

A polynomial differential equation is a linear one for all products of its states. Cut after some order, the
linear system can be solved with a known error, and it carries mean values. What was missing is the error of
the cut. Published bounds use the norm of the linear part, so they grow in time even for stable systems, or
they are for squares and dissipative systems only.

## Decision

1. The error of the cut is at most the error of the same cut for the scalar equation
   `r' = mu r + |F_0| + |F_2| r^2 + ...` with the logarithmic norm `mu`. The proof is in section 19 of the
   derivations. It covers any degree and a constant term. For squares it is a closed form.
2. The scalar errors are computed from above with sums of positive numbers.
3. The bound depends on the norm. It is computed in the given coordinates, in those of the eigenvectors and in
   those of the equation of Lyapunov; the smallest one counts.
4. Without a bound the call refuses. `horizon` tells how long a bound exists.
5. `moments` moves mean and covariance of a random start through the system, with the same bound.
6. The result is called bounded, not proved: the theorem holds and rounding has an allowance.

For a system at an equilibrium the cut of order `N` is the Taylor polynomial of the flow of degree `N`, which
`flow_expansion` computes too. New is the bound for all times, and the linear system for mean values.

## Measurements

- `python -m tools.groups_campaign --part carleman`: 300 random systems with 1 to 4 states, degree up to 4, a third
  of them with a constant term, against integration with a relative tolerance of `1e-12`: no violation. The
  bound divided by the error is 45 in the median. 28 calls were refused, all beyond the horizon.
- For one state the bound is the error itself.

## Consequences

- The bound uses norms. If different nonlinear terms cancel, it is much larger than the error.
- The number of unknowns grows like `N^n/n!`.
