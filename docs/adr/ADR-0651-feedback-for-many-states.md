# ADR-0651: Feedback for thousands of states, with a bound of its cost

- Status: Accepted
- Date: 2026-12-25
- Builds on: ADR-0650, ADR-0622

## Context

`dynamics.control.solve_continuous_riccati` works with full matrices. For a grid with 10,000 points the solution has
100 million entries, while the feedback for one actuator has 10,000. The same equation gives the stationary
covariance of a filter.

## Decision

1. `low_rank_riccati` uses the same iteration as `low_rank_lyapunov`. One small equation gives the weight of the new
   columns for real shifts, for pairs of complex shifts, with and without control. The published method has
   separate formulas for these cases.
2. The residual stays `W W'`. So the approximation is below the solution, which is the smallest cost.
3. The cost of the computed feedback is bounded for every system whose energy falls without control. The
   closed loop need not have this property: the proof uses the energy `|x|^2 + (|G|^2/a) x' X x`.
4. The gain is returned next to the factor, because it is what a controller needs.

## Measurements

- 10,000 temperatures, one heater, one sensor: 18 s, 27 columns. For a uniform start the cost is between
  `1.9598652321e-6` and `1.9598652362e-6`.
- 45 random systems with up to 40 states against `scipy.linalg.solve_continuous_are`: gains agree within `3e-10`
  relative, and all bounds hold. In eight cases SciPy reported eigenvalues too close to the imaginary axis; the
  residual here was below `1e-10`.
- In three cases with strong control the reported residual stayed above `1e-10` because of rounding, and
  `converged` was false.

## Consequences

- The open system has to be stable. Unstable systems need a first feedback; that is not done.
- The bound contains the factor `|G|^2 |X|/a`. With strong control and slow decay it can be a million times
  larger than the error, and a smaller tolerance helps.
