# ADR-0662: Lifted models with inputs, tubes and predictive control

- Status: Accepted
- Date: 2026-12-25
- Builds on: ADR-0634, ADR-0646, ADR-0657

## Context

Models of Koopman type are used for control because they are linear in functions of the state. Usually they are fitted to data as
`v(k+1) = A v(k) + B u(k)`, and the limits of the states are left to luck. The library had residuals for operators without inputs,
proved bounds of functions on boxes, and tubes for linear systems, but nothing for a controlled nonlinear system that says how far
a prediction can be off.

## Decision

1. `lifted_predictor` projects the equations on polynomials of a degree, and on other functions if wanted, over a region. What the
   matrices leave out is a function on the region, and its largest size is proved with Chebyshev models.
2. The inputs multiply the functions: `v' = (A + sum u_j N_j) v`. The model that is linear in the inputs is an option, so that both can
   be compared.
3. `tube` returns the states for given inputs with a radius. The radius is a sum over the steps of products of small matrices, not
   a growing set. The number of steps before the tube can leave the region is part of the result.
4. Between two times the state is bounded by the largest rate on the box that the step can reach, computed again on the smaller box
   that follows from it.
5. `LiftedController` linearizes the prediction in the inputs, solves quadratic programs with limits that are moved inwards, and
   calls a plan safe only if its own tube keeps the limits. If no safe plan is found, the last one is continued.
6. The words are "bounded" for tubes, because the matrix products carry an allowance for rounding, and "proved" for the residuals.

## Measurements

- Arm with 60 random torques, region of one radian: radius after 3 seconds 0.11 for the linearization, 0.17 for 21 functions without
  products, 0.04 for 10 and 0.005 for 21 functions with products.
- 300 random solutions of five systems with two or three states, random inputs, forces and errors of the start: the true
  state was in the tube at every step for which the tube is valid, and between the steps inside of its bounds. The
  radius was 7 to 43 times the error in the median, depending on the degree.
- 100 random closed loops of 15 steps, half of them with an unknown force: 1,476 of 1,500 steps had a guarantee, and no limit
  was broken during these.
- 21 functions of two states: 0.4 s for the model, 0.2 s for a tube of 60 steps, 0.6 s for one step of the controller with 20 steps
  ahead, all in pure Python.

## Consequences

- **Without products a lifted model is not better than a linearization** as far as proofs go. The residual contains the input times
  the slopes of the functions, and more functions do not make it small.
- The number of functions grows fast with the number of states. Three states with degree 3 need 20 functions, six states 84.
- For one given plan `verified_flow` is far narrower. The lifted model is useful because the effect of every input is known at once.
- The guarantee covers the horizon. That a safe plan exists at all later times is not proved.
- The source of the model without products, [REF-KORDA-MEZIC-2018B], was recorded from memory and is marked as unchecked.
