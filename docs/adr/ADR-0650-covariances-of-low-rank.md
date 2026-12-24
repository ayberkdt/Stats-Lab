# ADR-0650: Covariances of large linear systems as factors of low rank

- Status: Accepted
- Date: 2026-12-25
- Builds on: ADR-0427, ADR-0643

## Context

`numerics.linalg.solve_continuous_lyapunov` writes the equation of Lyapunov as one linear system for the
entries. The cost grows with the sixth power of the number of states, so ten states are a lot. The equation
of Sylvester was missing. Semi-discrete equations of heat, structures and networks have thousands of states
and few inputs, and their covariances are close to matrices of low rank.

## Decision

1. A new package `numerics.matrix_equations` in layer 0.
2. Full matrices: `solve_sylvester` and `solve_stein` through triangular forms, with the residual and the separation.
   `lyapunov_factor` computes a triangular factor of the solution without the solution (Hammarling).
   `StableForm` keeps the triangular form for several right-hand sides and for the transposed equation.
3. Sparse matrices: `low_rank_lyapunov` adds a few columns per shift. In every step the residual is known as
   `W W'`, so the approximation is below the solution.
4. The reported residual is a bound for the factor that is returned. The gaps of the linear solutions are
   measured in every step, and rounding has an allowance. Published versions track `W` alone.
5. The error is bounded if the energy of the system falls. `decay_rate` proves the rate with a factorization of
   Cholesky that covers its own rounding errors (Rump). Without a rate, `error` is `None` and `quadratic` refuses.
6. All shifts use one order of the unknowns and factors without exchanges, also for complex shifts. If that
   fails, a factorization with exchanges takes over.
7. Shifts: the best numbers for an interval if the approximate eigenvalues are real, else a choice among them.
   More shifts are used as long as the estimated cost falls.

`solve_continuous_lyapunov` stays: it works with fractions, and its interface is used elsewhere.

## Measurements

- 10,000 temperatures of a plate, one input, residual below `1e-10`: 14 s, 27 columns. The rate of decay takes
  4 s and is lower than the exact one by a factor `1 - 1e-5`. The target was 60 s.
- The same grid with transport: 24 steps, 13 different shifts, 20 s. With the general sparse factorization the
  same computation took 126 s; this led to item 6.
- Forty random systems with up to 40 states (symmetric, turning, without falling energy, with a mass
  matrix): the bounds held in all of them, and the residual of the factor was below the reported one.

## Consequences

- Systems with as many inputs as states gain nothing.
- Lightly damped systems need about one pair of shifts per vibration that the inputs excite.
- A rate of decay in the usual norm may not exist for a stable system. Other energies can be used through the
  mass matrix; finding a good one is not automated.
