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

## Consequences

- The known solution for the cart with a pole (cost 58.8) is reproduced with a
  residual of `1e-12`. A second local minimum with the lower cost 57.945 was found
  on the way, which is why the guide tells the user to try two first guesses.
- Limits are treated by collocation, by dynamic programming along a trajectory and
  by the grid method. The indirect method refuses them.
- Impulsive controls and problems with several phases are not covered.
