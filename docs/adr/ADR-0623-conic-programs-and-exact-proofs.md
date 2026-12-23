# ADR-0623: Conic programs, and proofs from their solutions

- Status: Accepted
- Date: 2026-12-23
- Builds on: ADR-0619 (recorded programs), ADR-0620 (dynamics)

## Context

Second-order cone and semidefinite programs were missing. Beyond their direct
use they are the way to global statements: a lower bound of a polynomial, a bound
of a probability from moments, a Lyapunov function. Existing tools give such
statements as floating-point matrices, and leave the step from there to a proof to
the user.

## Decision

1. One solver for the product of three cones: a primal-dual method with the
   scaling of Nesterov and Todd on the homogeneous embedding. It needs no feasible
   start, and an infeasible problem ends with a certificate instead of an error.
   The columns of each block are stored sparsely; everything else is dense and
   written in plain Python. Programs with a few hundred variables are the limit.
2. The status is never optimistic. `"optimal"` needs the tolerance for residuals and
   gap; otherwise the best point is returned as `"stalled"`.
3. A new area `numerics.optimize.polynomial`. Polynomials have rational
   coefficients and are obtained from ordinary Python functions.
4. The moment form is solved, not the form with the unknown matrices. It has far
   fewer unknowns, and the matrices of the squares are its multipliers.
5. A certificate is found by a second program that keeps the matrices as far from
   singular as possible, then rounded, balanced exactly, and checked by an
   elimination in rational arithmetic. `verify` uses only the stored numbers. A bound
   without a proof is reported as minus infinity.
6. Monomials that cannot occur are removed before. Without this step a problem
   with a zero at the origin, hence every stability problem, has only singular
   matrices and no certificate.
7. Probability bounds return the polynomial of the dual problem with two proofs. The
   bound is raised by a relative amount of about `1e-8` to make room for them. The
   proofs may have a higher degree than the moments. The first version did not allow
   this, and for a load with a known range it returned bounds up to 1.0 where 0.76
   is the best one.
8. Lyapunov functions are the multipliers of a program in two sets of moments. The
   function is rounded first, then both properties are proved for the rounded one.
   Strict inequality is shown by a positive definite matrix together with a pure
   power of every variable, not by an artificial comparison function. The first
   version compared with sums of even powers and failed for a cubic system from the
   literature.
9. Stability lives in `dynamics.stability`, because it speaks about differential
   equations.

## Consequences

- The minimum of the six-hump camel function is proved to lie above -1.0316286,
  and both minimizers are found, in 0.2 seconds.
- Markov's, Chebyshev's and Cantelli's inequalities come out as special cases, with
  proofs.
- The region of attraction of the reversed van der Pol equation for the usual
  quadratic form is proved up to the level 2.3027. The exact limit for this form lies
  below 2.3047.
- A polynomial that is nonnegative but degenerate at infinity, for example the
  function of Rosenbrock on the whole plane, gets no certificate. With a ball as a
  constraint it does.
- Problems with exponential or power cones are not covered.
