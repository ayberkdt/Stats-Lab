# ADR-0657: Reachable sets and proofs of safety

- Status: Accepted
- Date: 2026-12-25
- Builds on: ADR-0656, ADR-0619

## Context

`verified_flow` encloses all solutions from a box. The question of a user is different: does the system enter this
region or not? An enclosure that touches the region gives no answer. Simulated trajectories cannot prove that
the answer is no.

## Decision

1. A new package `dynamics.reachability` in layer 2.
2. `verify_safety` divides the initial set until every part is proved to stay away, or until one solution is proved to
   enter the region. The result is `SAFE`, `UNSAFE` with a witness, or `UNDECIDED` with the parts that are left.
3. The tolerance of the flow is set far below what the statement needs, because the boxes belong to whole time steps
   and only short steps have narrow ones.
4. `disturbed_tube` covers forces that may change at any time within bounds. An interval in the right-hand side of
   `verified_flow` stands for a constant, which is a much weaker statement.
5. `worst_case_output` answers the question for one output of a linear system in continuous time without an
   approximation: the adjoint system gives the worst forces and an integral for the largest value. The zonotopes of
   `linear_reachable_sets` have an error in proportion to the time step and need one matrix product per step; they are the
   choice if the whole set is needed.
6. For linear systems in discrete time `forward_sets` and `controllable_sets` use the exact operations of ADR-0656.
   `ControllableSets.control` returns an input, and checks that it leads into the next set.

## Measurements

- Pendulum over six seconds, limit 0.01 above the largest angle: with the usual tolerance of the flow 399 parts were
  not enough, with short steps three parts are, in 0.3 s.
- 40 random pendulums with a limit near the largest angle that simulation finds: 19 proved safe, 19 unsafe with a
  confirmed witness, 2 undecided after 100 parts. No answer was wrong.
- 700 simulated paths with constant, periodic and resonant forces never left their tubes.
- For `x' = -x + w` the computed deviation agrees with `w (1 - exp(-T))` within `1e-6`.
- Oscillator with and without damping, first-order system: the largest output is above the closed form by less than
  `1e-12`, also for a time span without end.
- Relative motion in orbit for one revolution with an unknown acceleration of `1e-6 m/s^2` on both axes: at most 13.7 m
  radially and 60 m along the track, in 7 ms.
- 100 random systems with up to six states against a quadrature of matrix exponentials: no difference beyond the error of
  the quadrature.
- Cart with limited force: the sets for one to eight steps take 2 ms. 37 random systems agree with one linear program for
  the whole horizon.

## Consequences

- The work for a nonlinear system grows quickly with the number of states whose initial values are uncertain.
- Sets from which a target can be reached are exact only without disturbances. There is no inner approximation for the
  disturbed case.
- Equations of Hamilton and Jacobi on grids, viability kernels of nonlinear systems and systems with jumps are not
  covered. `solve_hjb` gives an approximation without a proof.
