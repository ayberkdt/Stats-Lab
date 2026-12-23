# ADR-0622: Optimal control by methods that check each other

- Status: Accepted
- Date: 2026-12-23
- Builds on: ADR-0439 (sparse interior-point method), ADR-0619 (recorded
  programs, Taylor integrator), ADR-0620 (dynamics)

## Context

The library could estimate a state and propagate its uncertainty, but it could
not say what to do. Trajectories in the aerospace modules were optimized over a
few parameters of a fixed control law. Optimal control has several methods, and
each has a known weakness: direct methods are only as accurate as their grid,
indirect methods diverge from a poor start, dynamic programming is limited to few
states.

## Decision

1. A new area `dynamics.control` at layer 2, above the optimizers.
2. One statement, `OptimalControlProblem`, serves the direct and the indirect
   method. The direct method is robust, the indirect one is accurate and does not
   know the grid. The guide uses them together, and a test demands that they
   agree.
3. The indirect method asks the user for nothing. `H_u = 0` is differentiated
   once, so that the control becomes a state. A formula for the control, the usual
   source of mistakes, is never needed.
4. The Newton systems of collocation are eliminated by stages. The general sparse
   factorization of ADR-0439 needs a Hessian that is positive definite as a whole.
   For the cart with a pole it had to add large shifts and stopped far from the
   solution. The stagewise recursion needs positive curvature only where the
   constraints leave freedom. It solves the same problem in 16 iterations, and it
   is linear in the number of intervals.
5. For that purpose `minimize_interior_point_sparse` accepts a factorization from
   the caller. Its other routes are unchanged.
6. Recorded programs are compiled once. An evaluation repeated the search for the
   needed operations every time, which was half of the run time.
7. Differential dynamic programming keeps the second derivatives of the dynamics
   by default. They are exact and cheap here, and halve the number of steps or
   better.
8. The grid method for the equation of Hamilton, Jacobi and Bellman is limited to
   two states on purpose. A third one multiplies the effort by the square of the
   number of points per axis or more, and calls for a different method.
9. Covariance steering is built on the regulator. The first version corrected the
   free process only, and its result without constraints was 0.3 percent worse
   than the regulator, although the regulator is optimal. With the regulator as
   the base the unconstrained problem gives exactly the regulator.
10. The bounds for every law use Cantelli's inequality. They are the rational form
    of a distributionally robust chance constraint with known covariance.
11. The error of the cost divides intervals as well as the error of the state. The
    first version looked at the state alone. For an integrator its equation holds
    exactly on every grid: `x' = 0.01 u` with the cost `9 x^2 + 1e-4 u^2` was
    reported with an error of `4e-17` on eight intervals, although the cost was
    wrong by 0.24 percent. Now 24 intervals give it to `1e-6`.

## Consequences

- The known solution for the cart with a pole (cost 58.8) is reproduced with a
  residual of `1e-12`. A second local minimum with the lower cost 57.945 was found
  on the way, which is why the guide tells the user to try two first guesses.
- 300 random linear-quadratic problems with up to three states were compared with
  matrix exponentials of 50 digits. The cost of collocation was right to `7.4e-6`
  at the tolerance `1e-6`; extremals gave it to `2e-10` and the first costate to
  `7e-15`.
- 2000 random problems of covariance steering with full memory were solved as
  independent cone programs in the space of the noise. The costs agree to `1e-6`,
  and the same problems have no solution. 3000 bounded linear problems of
  trajectory optimization reach the optimum of their quadratic programs.
- Limits are treated by collocation, by dynamic programming along a trajectory and
  by the grid method. The indirect method refuses them.
- Impulsive controls and problems with several phases are not covered.
