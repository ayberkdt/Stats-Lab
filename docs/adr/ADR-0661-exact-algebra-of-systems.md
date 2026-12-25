# ADR-0661: Exact algebra of differential equations

- Status: Accepted
- Date: 2026-12-25
- Builds on: ADR-0619, ADR-0637, ADR-0646

## Context

The library integrates systems, bounds their solutions and fits linear operators to them. It could not say what a system
conserves, which transformations map solutions to solutions, or whether a nonlinear system is a linear one in other
coordinates. A user found this by hand or not at all. For the operator of Koopman there were residuals of finite models, but no
way to find the models that have none.

All these questions are linear algebra if the equations are polynomials with rational numbers, and most equations of
mechanics become polynomials with a few more variables.

## Decision

1. `polynomial_system` runs a recorded program on polynomials. Roots, quotients, exponentials, logarithms and trigonometric
   functions become variables with exact derivatives and exact relations. A function without such a form is refused.
2. Relations are kept as a reduced basis of Groebner, so that equal functions have equal forms. The computation stops with an
   error when it needs too much work.
3. A float is read as the decimal number that Python prints. The usual reading in this library is the binary value, but
   `0.1` as a fraction with 17 digits hides relations between parameters that the user meant.
4. Conserved quantities, symmetries and closed sets of observables are null spaces of matrices of fractions. The answers
   are complete within the stated space of functions, and they are not called proofs of more than that.
5. The number of independent quantities is the rank of their derivatives at a random point modulo a prime with 19 digits.
   This decides without a tolerance.
6. Solutions of closed sets use the exponential of a matrix of fractions in fixed point numbers of a few hundred bits, with a
   proved error. Additional variables enter with interval arithmetic. The reported error covers all rounding.
7. With noise, mean values are finite if the coefficients grow slowly enough. The result says whether this was seen.
8. The bracket of Poisson and the identity of Jacobi are checked exactly. The algebra of the conserved quantities is
   returned as a `LieAlgebra`, and `familiar_name` names it where its invariants decide it.

## Measurements

- 25 systems from the literature with 1 to 5 independent quantities: all numbers right, among them the quantities of
  Kovalevskaya, of Euler for two centers and of Henon and Heiles. All 76 quantities stay constant within `1e-37` along solutions with
  40 digits.
- The motion around one center has the algebras `so(4)`, `se(3)` and `so(3,1)` in space, and `so(3)`, `se(2)` and `sl(2)` in the
  plane, for 6 random energies; oscillators in 2 to 4 dimensions have `su(n) + R`.
- 100 linear systems behind random polynomial changes of coordinates: all found. The largest error of a state was `9e-17`
  of its size, always below the bound.
- 7 processes with noise in 10 random versions each: mean values and variances agree with their closed forms within the
  bound.
- The restricted problem of three bodies has no other polynomial quantity up to degree 5 in eight variables (0.4 s). The
  double pendulum with nine variables and degree 5 takes one second.

## Consequences

- Quantities that are not polynomials in the variables of the system are found only if they are sums of a polynomial and
  logarithms of known factors.
- Every additional distance adds a variable and a relation. Six centers of attraction are possible, many more are not.
- `numerics.lie._exact` moved to `numerics.linalg._subspaces`, because two packages use it. Both names are private.
- `exponential_action` stopped with an `OverflowError` when the bound of the growth was too large for a float. It now limits
  the step and reports an infinite bound. A result that is too large itself is an `ArithmeticError`.
