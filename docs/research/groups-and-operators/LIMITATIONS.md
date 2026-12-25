# Lie groups and operators: known limits

What the parts of this step do not do, and where a correct answer is easy to misread. Limits of single functions are in the pitfalls of the
guides. What was measured is in [COMPARISONS.md](COMPARISONS.md) and [verification.md](verification.md).

## 1. Groups

- **A covariance on a group is local.** `GroupNormal` describes small errors around a mean, and the covariance of a product is an estimate. For deviations of 10 to
  20 degrees the usual formula of second order is wrong by about one percent. For larger ones a `RotationFunction` or samples are the reference.
- **The best mean and the best network are proved only sometimes.** Means of widely scattered attitudes and networks with errors above 0.8 rad often have
  several good solutions. The interface then gives a gap and no claim.
- **Filters on groups are not always better.** If the heading is measured, the usual filter gives the same numbers in less time.
- **Exact structure needs exact coefficients.** Ranks and closed sets are facts for the fractions that were given. A parameter that was measured and
  rounded can change a rank.

## 2. Spectra and operators

- **A finite matrix is not the operator.** The error of an eigenvalue has three sources: the chosen functions, the data and rounding. The residual shows the first two
  together. It does not show eigenvalues that are missing, and noise of `1e-6` in the data lifts it above strict limits.
- **Continuous spectra have no eigenvalues.** For a map such as the shift only the constant passes the test. `SpectralDensity` is then the answer, and it is smoothed.
- **Lifted models need products of inputs and functions.** Without them they can be worse than a linearization.
- **Carleman linearization has a condition.** The damping has to exceed the nonlinear part. Outside of it the call refuses, although solutions may exist.
- **Eigenvalues say nothing about growth.** This is why growth has two bounds here. They are made for matrices with some dozens of rows.

## 3. Large systems and small models

- **Waves do not have small models.** A chain with little damping needs nearly all of its states.
- **The bound compares two models.** The error of the large model against the real thing is not in it.
- **A common space for all parameters pays only for many parameters**, and only if the matrix is a sum of fixed parts. Interpolated spaces have no bound.
- **Bounds need energy that falls from every start.** A stable system whose energy can grow first gets an estimate.
- **Memory states hold in a band.** Slower signals than the band are forgotten too early.
- **Fractional equations**: derivatives in space, orders that change with time, and noise with a memory as an input are not covered. A jump of a
  load has to be named.

## 4. Sets, safety and topology

- **A barrier that is not found proves nothing.** The search is limited to polynomials of a degree and to one form of proof. A far limit can be harder than a near
  one, because the proof covers all states up to it.
- **Boxes grow.** `verify_safety` divides the starts until the boxes are small enough. The number of parts rises quickly with the number of states.
- **A safety filter keeps a limit in continuous time.** Between two steps of a digital controller the limit can be passed by a little.
- **Proved numbers of parts are for few variables.** Two are easy, three can take minutes, and 6 of 100 sets in space stayed undecided. From four variables on
  the bounds of `certify_regions` are wide.
- **Equality is not decided.** A set that touches itself in a point or a feature of length zero is reported as undecided.
- **Regions of safety are for few states.** Two take seconds and three take minutes, because a grid has to follow the border of the region. The bounds of a least time
  are wide: about half of the time with 64 cells per state.
- **A state that has to be hit exactly is never proved safe.** A cart that must stand still without spending any fuel is an example. A controller that acts at fixed times misses such a state.
- **Not in this step**: states that jump at an instant, such as impacts; equations with kinks, such as dry friction, whose cells stay undecided where they cross the kink; and nonlinear sets
  in many dimensions.

## 5. Fields and media

- **Noise in space and time needs a scale.** In two dimensions the solution of an equation with white noise has no values at points, and `StochasticField` refuses such a
  question. It covers boxes with constant conductivity and noise whose covariance is a function of the Laplace operator.
- **Effective properties are for conduction and its relatives.** Elastic mixtures and materials with a direction at every point are not covered.
- **Corners of materials converge slowly.** Checkerboards with high contrast need fine grids; the gap between the bounds shows it.

## 6. Implementation

- Everything is written in Python. Compiled programs are faster by one to three orders of magnitude for plain linear algebra.
- The functions of this step refuse numbers that are infinite or missing. Of the two steps before, 40 functions were tried and five corrected. Other packages
  were not tried ([ADR-0671](../../adr/ADR-0671-numbers-that-are-not-finite.md)).
- "Bounded" results use theorems with an allowance for rounding. "Proved" ones contain all rounding errors, but the proofs were written and checked by people and
  tests and not by a machine, except for the statements that are named in [verification.md](verification.md).
