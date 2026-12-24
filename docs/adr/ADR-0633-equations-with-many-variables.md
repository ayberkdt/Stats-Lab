# ADR-0633: Equations with many variables in train format

- Status: Accepted
- Date: 2026-12-24
- Builds on: ADR-0622, ADR-0625, ADR-0626, ADR-0629, ADR-0631

## Context

The library solved elliptic equations with finite elements in one and two dimensions,
the equation of Fokker and Planck and that of Hamilton, Jacobi and Bellman on grids for one
and two states. With more variables a complete grid is out of reach. A train can hold the
solution, but its error has to be known without a finer grid to compare with.

## Decision

1. Elliptic equations on boxes: products of polynomials, a Galerkin system in train form,
   and a bound of the error from the equation itself. The bound contains all errors up to
   rounding. It is called one (`bounded`) only if the data are declared as polynomials and
   are.
2. Linear quantities have an enclosure with the solution of the adjoint problem. As a
   function of uncertain parameters they have a mean and a standard deviation with a
   bound of the error.
3. Diffusions: the rates are those of `DiffusionGrid`, so that both classes describe the
   same Markov chain. The matrix is assembled from the tables of single axes, without a
   sum of large matrices. Totals are constant by construction.
4. The error of a density in time has an upper bound. The growth that it needs comes from
   the tables of the rates. If a table is too large to be formed the growth is estimated,
   and `bounded` is false.
5. Optimal control: policy iteration with polynomials. The residual is measured on a
   finer grid, and a simulated path shows what the feedback really costs.
6. Reaction and diffusion are split, with exact exponentials for the diffusion.
7. Blocks of zeros in the cores of difference operators are used in products with NumPy.

## Measurements

- `-div grad u = f` with a product of sines in ten dimensions: 2.4 s, relative bound
  `2.3e-8`, error of a value `4.5e-11`.
- A rod with eight uncertain parameters: 3.9 s; bound of the error of a mean value in the
  mean square `7.1e-6`, observed `1.1e-6`; enclosure of its mean with a radius of `1.2e-10`.
- Linear processes with four states on 64 cells per axis: moments within 0.66 % after half
  a unit of time; 97 s. The total is constant to `1e-15`.
- Two states: matrix equal to that of `DiffusionGrid` to `1e-15`, stationary density within
  `4e-9`, exit times and committors within `1e-13`.
- Linear systems with quadratic cost and up to six states: values within `2.9e-11` of the
  Riccati solution.
- Two masses in double wells, coupled by a spring (four states): 1.4 s for the degree four,
  18 s for the degree six. The ranks are 25 and 47, where such tables can have 25 and 49 at
  most. Three masses (six states) with the degree three: 46 s and the rank 63 of 64.

## Consequences

- Three coupled double wells with 24 cells per axis: the equations for exit times stop
  at a residual of `1.4e-6` after two minutes. The method says so. Reversible systems have a
  symmetric form that would help; it is not implemented.
- Noise that is zero in some directions, as in Langevin dynamics, has an error of first
  order in the size of the cells, as in `DiffusionGrid`.
- The value functions of the coupled masses have full ranks. A train saves nothing there; it
  is only a way to store a polynomial. A low rank is a property of a problem, not of a
  method, and `TensorFeedback` reports the ranks.
- Stochastic partial differential equations are not part of this work.
