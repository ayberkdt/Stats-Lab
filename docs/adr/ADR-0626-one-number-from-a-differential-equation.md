# ADR-0626: One number from a differential equation, with its error

- Status: Accepted
- Date: 2026-12-23
- Builds on: ADR-0619 (recorded programs), `inverse.forward`, `inverse.adjoint`

## Context

`inverse.forward` has finite volume models on regular grids with exact adjoints.
They serve as test problems for inversion. A user with another equation, another
domain or another quantity had to write everything again. No function told how large
the discretization error of a result is, although every uncertainty budget needs
this number. For one variable the library had no way to represent a function and no
solver for boundary value problems.

A general package for partial differential equations is out of scope: mature ones
exist. The gap is a small one with a clear purpose, the error and the derivatives of
one number.

## Decision

1. `numerics.approximation` represents smooth functions of one variable by
   Chebyshev series and solves boundary value problems by collocation with the same
   series. Functions that need more than a few thousand terms are refused.
2. Roots are found by division of the interval with a bound on each part, not by
   eigenvalues. The bound shows that no simple root is missed, and no eigenvalue
   solver for nonsymmetric matrices is needed.
3. `numerics.pde` takes an equation as flux, source and boundary conditions. The
   linearization, the adjoint problem and the derivatives by parameters follow from
   the recording. The same code therefore solves conduction, elasticity and
   nonlinear diffusion.
4. The result is a number, not a field. `solve_for_goal` estimates the error of the
   number by the dual weighted residual and refines the mesh where this error comes
   from. The estimate is added to the value and reported.
5. The error is divided among the points with hat functions. The usual alternative
   needs second derivatives and jumps of the flux; the flux is only known as a
   recorded function here.
6. Interpolated boundary values are part of the estimate. The first version left
   this out, and the estimate was wrong by any factor for problems with curved
   boundary values.
7. The flow through a side with fixed values is the residual for a function that is
   one on this side. Where another side with fixed values follows, this function
   does not end at the corner. The part of the neighbour is subtracted. Without it
   the value had an error of first order and the estimate had the wrong sign, which
   a comparison with random manufactured solutions showed. A flow that the problem
   itself prescribes is refused as a goal.
8. Everything is plain Python. The adaptive meshes keep the number of unknowns small.

## Not included

- Time-dependent equations, stabilization for dominant convection, incompressible
  flow, three dimensions, discontinuous elements. Each of them is a project of its
  own, and none is needed for the purpose stated above.
- A guaranteed bound. The estimate is asymptotically right; guaranteed bounds exist
  for special equations only.

## Consequences

- On a domain with a reentrant corner the estimate is right within three per cent
  from two hundred unknowns on, and the corrected value is more accurate than the
  plain one by a factor between thirty and one hundred.
- For the flow through a side between two others with fixed values, 3400 unknowns
  give the corrected value to `3e-8` (`3e-4` without decision 7).
- A calculation with three thousand unknowns takes about ten seconds.
- The numerical error of a finite element result can stand in an uncertainty budget
  beside the uncertainty of its parameters.
