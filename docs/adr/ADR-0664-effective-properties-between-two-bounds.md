# ADR-0664: Effective properties between two bounds

- Status: Accepted
- Date: 2026-12-25
- Builds on: ADR-0510, ADR-0626, ADR-0634

## Context

Conductivities, stiffnesses and permeabilities of composites enter uncertainty studies as numbers from mixing rules. The rules
differ by a factor of two and more when the materials differ, and nothing says which one is right. The library could solve elliptic
equations on a domain but had nothing for a period, and no solver gave a bound for a medium with jumps.

## Decision

1. `effective_property` returns two matrices. The upper one comes from potentials, the lower one from fluxes without loss. Both hold
   whatever the grid and the accuracy of the solver; these decide only how near they are to each other.
2. The medium is a function or a picture. Functions are enclosed on every cell by a plane and a radius. A function with a jump
   is refused, because no such radius exists; kinks are allowed and cost accuracy.
3. Potentials and fluxes use one solver: a difference scheme with 2, 4 or 6 neighbours and conjugate gradients with Fourier
   transforms as preconditioner. The exact finite element system would give upper bounds that are 0.2 to 2 % better in the
   examples, with twice the number of iterations.
4. The word is "bounded", not "proved": the sums carry an allowance for rounding, and the fluxes lose nothing only up to rounding.
5. `per_mean` divides by the mean value. It turns the effective property of `exp(-V)` into the diffusion in a potential, so
   there is no second function for the same equation.

## Measurements

- See the parts `media` in [verification](../research/groups-and-operators/verification.md) for the comparison with closed forms.
- Fibres with 20 times the conductivity of the matrix, a picture of 64 x 64 cells: gap of the bounds 0.3 % at 10 % fibres and 1.4 % at 70 %,
  0.6 seconds in pure Python. Maxwell's rule is 16 % too low at 70 %.
- Smooth medium with contrast 10: gap 4.0 %, 0.7 % and 0.2 % for 32, 64 and 128 cells per direction.
- Checkerboard with contrast 10: gap 6 % with 64 cells per direction, with contrast 100 it is 67 %. The field is infinite at the corners, and
  equal cells do not resolve it.

## Consequences

- Scalar coefficients only. Media with directions of their own, elasticity and fluids are not covered.
- One period is one sample of a random medium. The scatter between samples has to be estimated, for example with multilevel sampling over the
  number of cells per pixel.
- Three variables are possible but slow in pure Python: 32 cells per direction took 17 seconds.
