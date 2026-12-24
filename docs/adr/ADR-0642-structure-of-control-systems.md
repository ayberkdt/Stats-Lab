# ADR-0642: Structure of nonlinear control systems

- Status: Accepted
- Date: 2026-12-24
- Builds on: ADR-0560 (power series), ADR-0629 to ADR-0636 (fields and brackets), ADR-0637

## Context

The library could compute optimal controls, but could not say whether a state can be reached at all.
For nonlinear systems the rank of a linear part is not enough: a car, a satellite with two wheels and
a hovercraft fail it and are controllable. `numerics.geometry` has brackets of fields at a point, but
no way from them to an answer.

## Decision

1. `ControlAffineSystem` holds the fields as functions. They are expanded once in power series, and all
   brackets and derivatives along fields are computed on the series.
2. With rational numbers everything is exact, and ranks are theorems. For this the power series of
   `exp`, `sin`, `cos` and other functions stay rational at points where their coefficients are rational
   (`sin` at 0, `log` at 1, `sqrt` at squares). Elsewhere the exact series refuse as before, and the
   program goes on with floats, a tolerance, and `exact = False`.
3. Brackets are numbered by words of Lyndon, so that no bracket is counted twice.
4. `small_time_controllability` checks the sufficient condition of Sussmann with the weights 1, 1/2, 1/3
   and 1/4 of the drift, with the average over exchanges of the inputs, and the rank of the linear
   part. For one input it also checks the necessary condition for `[g, [g, f]]`. Otherwise the answer is
   `undecided`. The program never says "not controllable" because a sufficient condition failed.
5. `observability` returns the directions in which no output changes, not only a rank.
6. `LinearizingFeedback` computes the inputs at a state from the same series.
7. `feedback_linearizability` states the order up to which identities of fields were compared.

Not done: controllability in the large, necessary conditions for several inputs, the search for an
output that linearizes the whole system, and planning of paths along brackets.

## Verification

The tests contain 30 systems with known answers, all in rational numbers: vehicles with up to two
trailers, a rolling ball, the normal forms of Heisenberg, Martinet, Engel and Cartan, rigid bodies with
one and two torques, orbits with radial and tangential thrust, a hovercraft with one and two thrusters,
polynomial examples from the literature on short-time controllability, the system of Lorenz, a flexible
joint, and a ball on a beam. Thirty random linear systems agree with the matrix of Kalman.

## Consequences

- The cost grows with the number of words: `m^k/k` brackets of the length `k`. A depth of six with two
  inputs takes a few hundredths of a second for six coordinates.
- Coordinates in which the fields are polynomials, such as the vector of Gibbs, give exact answers at
  every rational point.
