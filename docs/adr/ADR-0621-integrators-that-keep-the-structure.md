# ADR-0621: Integrators that keep the structure, and their analysis

- Status: Accepted
- Date: 2026-12-23
- Builds on: ADR-0619 (recorded programs), ADR-0620 (dynamics)

## Context

The library had accurate integrators: Dormand-Prince and, since ADR-0619, a
Taylor method. For a mechanical system over a very long time accuracy per step is
not enough. A small systematic error of the energy adds up, and a rotation matrix
that is integrated as nine numbers stops being a rotation. Methods for these
cases are known, but the user usually gets the method without the means to say
what its error does.

## Decision

1. A new area `dynamics.geometric`. A `HamiltonianSystem` is recorded once; its
   gradient is formed by the chain rule. Whether `H = T(p) + V(q)` is read from the
   record, so that an explicit method is never applied to a system for which it is
   not symplectic. This error is silent in other libraries.
2. Three families and no more: explicit compositions for separable systems, Gauss
   methods for all others, and a variational integrator for Lagrangians with
   constraints and friction. They cover the cases with one well understood method
   each.
3. Rotations have their own integrator. The rigid body is split into rotations
   about the principal axes, so that the momentum in space is exact. Equations on
   other matrix groups take the method of Munthe-Kaas, linear equations the
   Magnus method.
4. Backward error analysis is a function, not a remark. The logarithm of the
   composition is computed in the free algebra of two letters and turned into
   nested Poisson brackets on the recorded program. The result is again a
   `HamiltonianSystem`: its energy can be monitored in place of the energy that the
   method does not keep.
5. The Birkhoff normal form is computed in complex canonical coordinates with
   polynomials of any degree. A resonance raises an error that names the integers;
   resonant terms are not kept, because the result would no longer be a function
   of the actions.
6. The same steps run on truncated series. `symplectic_map` returns the motion of a
   neighbourhood as a `TaylorMap`, which the existing functions for moments and
   compositions accept. `symplectic_defect` measures any Taylor map, so that the loss
   of structure of a general integrator is a number.

## Consequences

- The normal form reproduces the closed quartic coefficients at the triangular
  points of the restricted three-body problem to 13 digits, and the mass ratio
  0.0109136677 at which the determinant of Arnold vanishes to ten digits.
- The step is constant. A variable step that keeps the structure needs a time
  transformation; it is not provided. For close encounters the Taylor integrator is
  the better choice.
- The method of Wisdom and Holman for planetary systems is not provided. It is a
  splitting with a Kepler solver as one factor and belongs next to an ephemeris,
  not here.
- The table of the composition weights of orders six and eight is typed in. A test
  checks the power sums and the observed orders, not each digit.
