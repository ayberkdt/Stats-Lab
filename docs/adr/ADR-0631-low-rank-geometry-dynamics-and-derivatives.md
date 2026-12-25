# ADR-0631: Low-rank geometry, dynamics and derivatives

- Status: Accepted
- Date: 2026-12-24
- Builds on: ADR-0624, ADR-0629, ADR-0630

## Context

Tables that change with time, that are optimized, or that are the solution of a system
with parameters need more than an algebra. The steps must not leave the small ranks, and
the error of a step must be known.

## Decision

1. `TangentSpace` provides the projection onto the directions that keep the ranks, a
   retraction and a transport. A train whose ranks are not minimal is refused, because
   the tangent space is not defined there.
2. Three integrators, because no single one fits all problems. `evolve_linear_train` is
   implicit and returns an upper bound of its error if the growth of the solutions is
   known. `evolve_train` is explicit, adapts the ranks and returns an estimate.
   `evolve_projected` keeps the ranks and reports the part of the equation that they
   cannot follow. `TrainEvolution.bounded` says which kind of error is given.
3. A stated growth is checked with every computed table. A wrong one is refused as soon
   as a table contradicts it.
4. Linear functions such as a mass can be kept exactly through every truncation.
5. Derivatives of a quantity of a solution use the adjoint system. The value is corrected
   with the residual, and bounds for the errors of value and derivatives follow from the
   two residuals.
6. The derivative of a truncation is given only for matrices and with its gap. A gap
   below a limit raises `NonDifferentiableError`.
7. `FixedRankMatrices` connects the second-order optimizers of `numerics.optimize` with
   matrices of small rank.

## Measurements

- Orders of `evolve_projected` for a problem whose ranks follow only in part: 1.00 and
  2.02.
- Smallest singular value from `1e-2` to `1e-12`: the error against the full solution
  does not grow. In 24 problems it stayed the same or fell, by a factor of up to 3.6. The
  error of the steps alone does grow if the ranks cannot follow; the second order is lost
  there. This is documented at the method.
- A heat equation with six indices of length 16 and a tolerance of `1e-6`: 15 steps, 22 s
  with NumPy, error `7e-7`, bound `1.1e-5`.

## Consequences

- Plain Python is about fifty times slower for the implicit method. It is meant for
  small examples there.
- A dynamical Tucker approximation is not provided. A train covers matrices and tables
  with more indices with one algorithm.
- The derivative of a truncation with three or more indices is not provided. If nothing
  is dropped it is the projection onto the tangent space.
