# ADR-0629: Tensor operators and solvers that know their error

- Status: Accepted
- Date: 2026-12-23
- Builds on: ADR-0624 (tensor trains for models with many inputs)

## Context

ADR-0624 left out linear systems in train format because no part of the library needed
them. Equations in many dimensions, densities and low-rank dynamics all need them.

The review of the existing trains found two defects. A rank limit could break the
tolerance of a truncation without a word. And for entries below about `1e-154` the squares
in the norm vanished: the table was cut to rank one, and the norm was zero. Results in
SI units of small quantities can have this size.

## Decision

1. The error of a truncation is computed from the singular values that were dropped and
   returned in a report. If a rank limit breaks the tolerance, the report says so, and the
   short forms `round` and `from_array` warn. `tolerance=None` states that only the rank
   matters.
2. The allowed error is spent like a budget over the bonds, not in equal shares.
3. All algorithms run on small matrix kernels with two implementations: lists of floats,
   and NumPy when the user has selected that backend. Powers of two are kept apart.
4. `TensorMatrix` holds matrices in train form. Its form for complete vectors is a
   `LinearOperator`, so that the solvers of `numerics.linalg` work with it.
5. Three alternating solvers share one implementation. `"amen"` is the default. The small
   systems are solved by conjugate gradients or GMRES in a rotated basis, in which the
   preconditioner is exact for Laplace operators; very small ones by elimination.
6. `converged` depends on one number only: the residual of the returned train, computed
   anew from the given matrix and right-hand side. The residuals of the small systems
   steer the iteration and are reported as history.
7. The caller states the structure of the matrix. A false statement ends with an error
   where it can be detected: missing symmetry always, missing definiteness when a
   direction of negative curvature is met. General matrices are solved through the normal
   equations, because a projection of a regular matrix can be singular.
8. Conjugate gradients and GMRES on trains are provided as independent methods. They are
   slower by one to two orders of magnitude in the benchmarks.
9. The inverse of a Kronecker sum is a sum of exponentials with a bound of its error. The bound
   is derived in closed form and does not contain the condition number.
10. A certificate is separate from every solver. It uses integers of any length and
    covers all rounding errors.
11. A system without a structure is solved with all unknowns at once if there are at most
    200 of them in plain Python or 4,200 with NumPy. The normal equations square the ranks
    and the condition number. A feedback with four states and the degree four, whose ranks
    are 25, took 87 s with them; with this decision and the next one it takes 2.5 s. The
    residual of the decomposed solution decides as before.
12. `product` with a tolerance returns a truncated product. It forms the table if the
    multiplied ranks would need more than four times its entries.

## Alternatives considered

- *NumPy as a requirement for tensors.* Rejected: the package has no dependency. Plain
  Python solves a Poisson problem with six indices of length 32 in a few seconds.
- *Trusting the small residuals*, as is common. Rejected: in random tests they were below
  the tolerance while the residual of the system was not.
- *Best approximations by exponentials* from tables. They need about half as many terms,
  but their coefficients cannot be checked by a short argument.
- *Interval arithmetic for certificates.* The intervals grow with the number of cores;
  exact integers do not, and they are not slower at these sizes.

## Consequences

- `round(1e-12, max_rank=2)` now warns when the limit is too small. Callers that want a
  fixed rank pass `tolerance=None`.
- `max_rank` defaults to `None` instead of a very large number.
- Ranks of the solution above about 30 are slow in plain Python.
- The residual says little for matrices with a bad condition. `error_bound` and the
  certificates need a bound of the smallest singular value, which exists for Kronecker
  sums and has to be supplied for other matrices.
