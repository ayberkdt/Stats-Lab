# ADR-0625: Stochastic dynamics from one description

- Status: Accepted
- Date: 2026-12-23
- Builds on: ADR-0619 (recorded programs), `stats.processes.sde`

## Context

The library had scalar processes with known solutions, Euler and Milstein steps for
one state, and filters that use process noise. Four questions of engineers were
open. How do several states with several noises evolve? How long does it take until
a rare event happens? Is a system with a noisy parameter stable? How does a cloud of
interacting particles spread?

## Decision

1. A new area `dynamics.stochastic` at layer 2. A process is a drift and a noise
   matrix, written once. The derivatives that the schemes need are formed from the
   recording, so that the user never supplies them.
2. The calculus is an explicit argument. The conversion between Ito and
   Stratonovich is exact.
3. Schemes are separated by purpose: paths (`"milstein"`, `"heun"`) or mean values
   (`"weak2"`). Schemes of order one for paths refuse noises that do not commute.
   Without this test they would silently have the order one half. The random double
   integrals that would remove the restriction were left out: their simulation costs
   more than the smaller step that they save in most cases.
4. For one and two states the generator is discretized once, as a Markov chain with
   exponentially fitted rates. Every question becomes a linear system with this one
   matrix or its transpose. Central differences would be of the same order, but give
   negative densities when the drift is strong.
5. The chain is solved by elimination without pivoting. `DominantFactor` was taken
   out of the solver for optimal feedback and is now shared by both. The row sums are
   passed separately and no step subtracts. With a stored diagonal the first version
   lost the equilibrium of two wells as soon as the barrier was thirty times the
   noise, which a comparison with integrals at random parameters showed; now the
   barrier can have several hundred times the noise.
6. Stability under noise has two functions with different names, because the two
   notions differ and are often confused.
7. The steepest descent of a free energy is provided in one state. In several states
   every step is an optimal transport problem of its own; this is another project.

## Not included

- Stochastic partial differential equations. A useful solver needs a spatial
  discretization and a statement about the noise in space; `numerics.pde` would be
  the place, once there is a use for it.
- Stochastic averaging. For two states `almost_sure_rate` answers the usual question
  of it without an expansion for weak noise.
- Noises that couple the states on a grid. A rotation of the coordinates removes a
  constant coupling.

## Consequences

- A mean exit time of `1e10` time units costs as much as one of ten.
- In one state the equilibrium is exact at the centers of the cells. In two states
  with detailed balance the same holds; without it the error is of second order in
  the size of the cells.
- The cost of two states grows with the cube of the cells along one axis. Up to about
  80 by 80 cells are practical in plain Python.
