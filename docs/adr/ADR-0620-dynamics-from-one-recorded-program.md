# ADR-0620: Dynamics from one recorded program

- Status: Accepted
- Date: 2026-12-23
- Builds on: ADR-0619 (recorded programs, Taylor integrator)

## Context

The library propagates uncertainty through models, but it could not say what a
model does: whether it is chaotic, where an equilibrium loses its stability,
which orbits exist and where solutions separate. Such statements decide whether a
linear propagation is meaningful at all. The usual tools (AUTO, MatCont) are
separate programs with their own problem descriptions and use difference
quotients for higher derivatives.

## Decision

1. A new domain `dynamics` at layer 1. It depends on `numerics` only, so that
   propagation, filtering and the aerospace models can use it.
2. All routines take a `TaylorFlow`. The derivative of the flow, the derivative
   in parameters and the second and third derivatives of the normal forms come
   from the same record. There is no step size of a difference quotient anywhere.
3. One tracer for all branches. `trace_curve` knows equations, tangents and test
   functions only. Equilibria, orbits in a parameter and symmetric families are
   three problems for it.
4. Events are located on the curve by the corrector, not interpolated.
5. The determinant that detects branch points is divided by the largest entry of
   the matrix. Scaling every row by its own maximum, which is good for the
   solution of the system, makes the determinant jump over zero when a row
   vanishes. That is what happens at the branch point of the halo orbits, where the
   equation out of the plane decouples; the first version located it with an
   error of `2e-3`, the present one to rounding.
   The same determinant shows whether a step has left the curve. Between two curves
   that nearly cross it changes its sign by a jump. The first version took such a
   step for a branch point and went on along the other curve.
   A branch point itself is enclosed and interpolated, because the correction is
   singular there and points beside it fall on the other branch.
6. Periodic orbits are corrected with the step of least norm. The free phase and
   the family of a conservative system need no artificial condition then.
7. A periodic orbit is not accepted when its velocity vanishes. Near a Hopf point
   Newton's method likes to converge to the equilibrium, which closes after any
   time. `orbit_from_hopf` prescribes the amplitude and solves for the parameter.
8. Symmetric orbits have their own route over half of the period, because the
   conserved quantity makes the full problem degenerate and because the branch
   from planar to halo orbits is simple there.
9. Many trajectories are integrated together with NumPy arrays as operands of the
   same recurrences. Every trajectory keeps its own steps, so the result is the
   same as one by one.
10. The seeds of a stable manifold use the derivative of the backward flow but
    points of the forward solution. After a backward run over one period the base
    points of a strongly attracting orbit were wrong by `1e-7`, more than the
    distance of the seeds in some cases.
11. `ThreeBodyProblem` lives in `engineering.aerospace`. It is a model; the methods
    are not specific to it.

## Consequences

- `dynamics` is experimental.
- Continuation of tori, homoclinic orbits and codimension-two points is not
  covered.
- The first Lyapunov coefficient is given for a unit eigenvector. Published values
  with another normalization differ by a positive factor; the documentation says
  so.
- Ridges of the finite-time exponent are called candidates for barriers.

## Verification

- `tests/test_dynamics_exponents.py`: linear systems, `log 2` for the logistic map,
  trace identities, the separatrix of the pendulum as a ridge, ensembles against
  single integrations.
- `tests/test_dynamics_bifurcations.py`: folds, branch points and Hopf points in
  closed form; the coefficient of the Brusselator in closed form and from the
  amplitude of its periodic orbits.
- 800 branches of equilibria of random cubic fields with one to four states against
  an independent continuation with steps of 0.004: 1414 folds, Hopf points and
  neutral saddles, the same lists, places equal to `1e-14`. The first version
  differed on nine of 740 branches, by a step to another curve or by two events
  within one step. One branch still differs: it leaves the range of the parameter
  for less than a step.
- 60 families of periodic orbits in random curved coordinates with two to four states,
  whose periods, multipliers, folds, branch points and tori are known: 1,658 orbits,
  periods equal to `2e-15`, multipliers to `2e-14`, all 112 special orbits found, their
  parameters equal to `3e-8`.
- `tests/test_dynamics_orbits.py`: the van der Pol oscillator with 14 digits, a
  published orbit of the Lorenz system, constructed systems with known
  multipliers for the fold of cycles, the period doubling and the torus, the
  elliptic integral of the pendulum, and a halo orbit that closes in an
  integration with 20 digits outside of the package.
