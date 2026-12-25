# Lie groups and operators: comparisons

Where do the methods of this step help, and where is a simpler method as good or better? Every question was chosen before it was run, and nearly all contain a problem
on which the simpler method was expected to do well. Three cases were extended after a first run, because its result asked for it: fixed parts in section 7, the named
load in section 8, the nearer limit and later the cells in section 9. The first results are in the tables as well. The numbers come from `python benchmarks/groups_and_operators.py` on one core of a cloud machine;
`python benchmarks/groups_report.py` writes the tables. The library is written in Python without compiled code, so times of other programs in compiled
code are not a judgement about the methods.

## Summary

| Question | The new method helps | The simpler one is as good or better |
|---|---|---|
| Vehicle that maps landmarks | if nothing measures the heading: the usual filter claims half of its real error | if a compass measures it: same result, less time |
| Attitudes from relative measurements | above 0.8 rad of error: a local search misses the best solution in 8 to 20 of 40 networks | up to 0.4 rad: the local search is always right and five times as fast |
| `exp(t A) v` | for thousands of unknowns, and whenever a bound is needed | up to some hundred unknowns, or for many vectors |
| Eigenvalues from data | without noise the residual separates true from false | with noise in the data the strict limit rejects the true ones as well |
| Predictions with inputs | products of inputs and functions: radius 20 times smaller | without products a lifted model is worse than a linearization |
| Small models | heat: 4 balanced states are more accurate than 30 waves | waves with little damping: 36 of 40 states are needed |
| Models for all parameters | fixed parts: time per model does not depend on the size | few parameters, or a matrix that is no sum of parts: reduce each system anew |
| Equations with memory | smooth: `1e-11` in 0.02 s against `5e-7` in 1 s | a load that is switched at an unknown time |
| Proof of safety | a barrier or cells cover all times in seconds, and cells also say what is lost | far limits: boxes and simulations succeed, the barrier does not |
| Separate regions of failure | finds all three regions with proved bounds | from four variables on the bounds are wide |
| Moments of a process | exact if a closed set exists | a pendulum has none; then samples are the way |
| Random mixtures | several grids: ten times less work | none seen |

Three comparisons changed the library. The common space for all parameters was slower than a new reduction until systems of fixed parts got tables
([ADR-0669](../../adr/ADR-0669-families-of-fixed-parts.md)). The solver for equations with memory refused every switched load until the times
of the switches could be named ([ADR-0668](../../adr/ADR-0668-memory-and-fractional-derivatives.md)). And no way of section 9 found the whole region of safe
starts, which is why `safe_region` was written ([ADR-0670](../../adr/ADR-0670-regions-that-a-controller-can-keep.md)).

## 1. A vehicle that maps landmarks

A vehicle drives on a circle among four unknown landmarks and sees where they are relative to itself. Nothing measures the direction of north. 40 simulated
drives of 60 steps:

<!-- table: filters -->
| Filter | Claimed | Real | Real over claimed, squared | Time per run |
|---|---:|---:|---:|---:|
| on the group, heading not measured | 5.06° | 5.44° | 1.16 | 0.15 s |
| usual, heading not measured | 2.98° | 5.52° | 3.70 | 0.12 s |
| on the group, heading measured | 0.61° | 0.55° | 0.81 | 0.14 s |
| usual, heading measured | 0.61° | 0.55° | 0.81 | 0.11 s |
<!-- end -->

The usual filter believes that it learns the heading. The filter on the group does not, and its error agrees with its claim. If a compass
measures the heading and the start is known well, both give the same numbers, and the usual filter is faster.

## 2. Networks of attitudes

Twelve attitudes, a chain of measurements between neighbours and twelve more links. The local search starts from the chain and improves one attitude after the other:

<!-- table: averaging -->
| Error of a measurement | Best solution proved | Missed by the local search | Time with proof | Time of the local search |
|---|---:|---:|---:|---:|
| 0.1 rad | 40 of 40 | 0 of 40 | 40 ms | 7.2 ms |
| 0.4 rad | 40 of 40 | 0 of 40 | 43 ms | 8.3 ms |
| 0.8 rad | 13 of 40 | 8 of 40 | 0.34 s | 14 ms |
| 1.2 rad | 2 of 40 | 20 of 40 | 0.39 s | 16 ms |
<!-- end -->

For errors up to 0.4 rad (23 degrees) the local search never missed. Beyond that it often ends in a worse solution and does not say so. The method with proof does not
always succeed either: for errors of 1.2 rad only a few solutions are proved, but then it reports a gap.

## 3. Exponentials of large matrices

Heat and a flow along a line, `exp(t A) v` for one vector:

<!-- table: actions -->
| Unknowns | `exponential_action` | Bound | Difference | `matrix_exponential` | SciPy `expm` |
|---|---:|---:|---:|---:|---:|
| 20 | 17 ms | 3.2e-13 | 5.7e-15 | 12 ms | 1.6 ms |
| 80 | 0.17 s | 1.5e-10 | 2.9e-11 | 0.64 s | 0.82 ms |
| 320 | 2.6 s | 6.0e-10 | 5.8e-11 | 71 s | 0.11 s |
| 5,000 | 1.1 s | 4.1e-10 | – | – | – |
<!-- end -->

The bound is always there and holds. For a full matrix in memory SciPy's compiled `expm` is faster at all sizes that it can store in this
table; it gives no bound. For 5,000 unknowns the full exponential has 25 million entries, and only the action is practical.

## 4. Eigenvalues from data

A system with nine known eigenvalues, 600 pairs of states, and six functions that belong to no closed set. An eigenvalue counts as true if it is within 0.01
of a known one:

<!-- table: spectra -->
| Noise | All | Residual ≤ 0.1 | ≤ 0.01 | ≤ 1e-8 |
|---|---:|---:|---:|---:|
| none | 9 true, 6 false | 9 true, 4 false | 9 true, 1 false | 9 true, 0 false |
| 1.0e-6 | 9 true, 6 false | 9 true, 4 false | 9 true, 1 false | 1 true, 0 false |
| 1.0e-3 | 9 true, 6 false | 9 true, 4 false | 9 true, 1 false | 1 true, 0 false |
<!-- end -->

Without noise all nine true eigenvalues have residuals below `1e-8` and no false one does. Noise of `1e-6` in the states is enough to lift the residuals of the true ones above that
limit. A limit has to be chosen with the noise in mind; at 0.01 one false eigenvalue passes in all three cases.

## 5. Predictions with inputs

Radius of the proved tube around the angle of a swinging arm after 60 random torques:

<!-- table: predictions -->
| Model | Radius, small swing | Radius, large swing | Time for the model | Time per prediction |
|---|---:|---:|---:|---:|
| linearization | 1.1e-4 | 0.11 | 32 ms | 23 ms |
| 21 functions, no products | 4.0e-5 | 0.17 | 0.43 s | 0.28 s |
| 10 functions with products | 3.6e-7 | 0.039 | 0.15 s | 68 ms |
| 21 functions with products | 4.2e-10 | 5.1e-3 | 0.61 s | 0.29 s |
<!-- end -->

More functions do not help by themselves. Without products of the inputs and the functions, 21 functions give a wider tube than the linearization for the large swing.
For the small swing the linearization is sufficient for most purposes, `1e-4` rad.

## 6. Small models

Heat in a plate from a heater to a sensor:

<!-- table: reduction -->
| Model of 576 states | Error | Bound | Time |
|---|---:|---:|---:|
| balanced states, 2 | 7.2e-4 | 8.8e-4 | 0.48 s |
| balanced states, 4 | 6.5e-6 | 7.1e-6 | 0.53 s |
| balanced states, 6 | 3.0e-8 | 3.1e-8 | 0.63 s |
| sine waves, 5 | 0.019 | 0.066 | 81 ms |
| sine waves, 10 | 1.7e-3 | 7.4e-3 | 99 ms |
| sine waves, 30 | 3.7e-5 | 1.0e-3 | 0.24 s |
| sine waves, 56 | 1.4e-6 | 2.8e-4 | 1 s |
<!-- end -->

The bound of balanced states is close to the error, that of the waves is four to two hundred times larger. A chain of 20 masses with little damping, pushed at one end and seen at the other, is the
opposite case: 36 of its 40 states are needed for an error of 10 %, and 38 for 1 %. What travels cannot be left out.

## 7. Models for every value of a parameter

A plate with fibres, models with four states for random ratios of the conductivities:

<!-- table: families -->
| Way | Before, 400 states | Each | Before, 1600 states | Each | Median error | Median bound |
|---|---:|---:|---:|---:|---:|---:|
| new reduction | < 0.1 ms | 0.36 s | < 0.1 ms | 1.9 s | 2.1e-6 | 2.3e-6 |
| one space, any matrix | 5.6 s | 0.55 s | 24 s | 1.8 s | 2.1e-6 | 9.3e-6 |
| one space, fixed parts | 6.8 s | 0.25 s | 29 s | 0.25 s | 2.1e-6 | 9.7e-6 |
| interpolated spaces | 1.6 s | 24 ms | 7.4 s | 0.1 s | 7.5e-6 | – |
| nearest given model | 1.6 s | < 0.1 ms | 7.4 s | < 0.1 ms | 7.6e-4 | – |
<!-- end -->

For a few ratios nothing beats a new reduction. The common space for any matrix costs as much per ratio and needs a preparation. With fixed parts the
time per ratio stays the same when the plate has four times as many unknowns. Interpolated spaces are the fastest and have no bound.

## 8. Equations with memory

A relaxation of order 1/2 and the same with a load that is applied at `t = 0.7`. The largest error is taken over the last nine tenths of the time:

<!-- table: memory -->
| Problem and method | Largest error | At the end | Time |
|---|---:|---:|---:|
| relaxation, predictor and corrector, 50 steps | 3.4e-4 | 1.7e-4 | 0.35 ms |
| relaxation, predictor and corrector, 200 steps | 3.5e-5 | 1.9e-5 | 3 ms |
| relaxation, predictor and corrector, 800 steps | 4.0e-6 | 2.3e-6 | 53 ms |
| relaxation, predictor and corrector, 3,200 steps | 4.8e-7 | 2.8e-7 | 0.97 s |
| relaxation, `solve_fractional` | 1.3e-11 | 1.0e-11 | 18 ms |
| load switched on, predictor and corrector, 50 steps | 9.2e-3 | 7.0e-5 | 0.23 ms |
| load switched on, predictor and corrector, 200 steps | 0.075 | 5.2e-4 | 3 ms |
| load switched on, predictor and corrector, 800 steps | 0.038 | 1.3e-4 | 54 ms |
| load switched on, predictor and corrector, 3,200 steps | 0.019 | 3.2e-5 | 0.97 s |
| load switched on, `solve_fractional` | refused | refused | 2.7 s |
| load switched on, `solve_fractional`, time of the load named | 1.1e-11 | 8.1e-12 | 41 ms |
<!-- end -->

The older method converges slowly but asks for nothing. The new one refuses if a jump is not named.

## 9. Proofs of safety

An oscillator whose limit cycle repels. Solutions start in a disc and must stay within a distance of 2 or 3 from the origin. The table shows the largest radius of the disc, in
steps of 0.2, for which each way showed safety:

<!-- table: safety -->
| Way | Radius, limit 2 | Time | Radius, limit 3 | Time |
|---|---:|---:|---:|---:|
| simulation | 1.4 | 50 ms | 1.4 | 53 ms |
| barrier of degree 2 | none | 0.32 s | none | 0.34 s |
| barrier of degree 4 | none | 1.8 s | none | 1.9 s |
| barrier of degree 6 | 1.4 | 3.5 s | none | 10 s |
| boxes up to time 6 | 1.4 | 49 s | 1.4 | 50 s |
| cells for all times | 1.2 | 5.6 s | 1.4 | 15 s |
<!-- end -->

The barrier of degree 6 reaches the same radius as the simulation, for all times and with a proof in rational numbers. The farther limit is the easier
question for a person, but not for the barrier: its condition has to hold in the whole region up to the limit, and between 2 and 3 solutions run away.
A proof for the near limit answers both questions. The boxes need no such choice, take longer, and end at a time. Their starts are the square inside of the disc.

The cells are those of `safe_region` with 128 cells per state. For the near limit they show a smaller disc, because a strip without an answer surrounds the safe
cells. But they do not look for a disc. For the near limit the proved region has an area of 9.0, the largest disc of the table 6.2, and at most 10.2 is possible: all other starts
within the limit are proved to leave. None of the other ways says anything about those.

## 10. Separate regions of failure

A machine with an absorber moves too much in three separate regions of speed and damping:

<!-- table: regions -->
| Way | Probability | Regions | Time |
|---|---:|---:|---:|
| 4,000,000 samples | 0.02282 ± 0.00007 | – | 0.26 s |
| `certify_regions` | 0.02258 to 0.02305 | 3 | 0.81 s |
| design points | refused | – | 7.8 ms |
<!-- end -->

The search for design points refuses, because its first step does not converge on this limit. The samples agree with the proved interval, but they do not say that there are three
regions. The method pays for its proof with the number of variables. A plane at the distance 3, where a design point is exact:

<!-- table: planes -->
| Variables | `certify_regions` | Exact | Time |
|---|---:|---:|---:|
| 1 | 0.00129 to 0.00139 | 0.00135 | 5.3 ms |
| 2 | 0.00128 to 0.00142 | 0.00135 | 86 ms |
| 3 | 0.00114 to 0.00159 | 0.00135 | 2.6 s |
| 4 | 0.00048 to 0.00272 | 0.00135 | 3.4 s |
<!-- end -->

## 11. Moments of a process with noise

The variance of a direction that turns with a random rate:

<!-- table: moments -->
| Way | Error of the variance 0.2225 | Time |
|---|---:|---:|
| exact | 2.8e-17 | 2 ms |
| linearization | 0.22 | 23 ms |
| 1000 samples | 1.5e-3 | 0.36 ms |
| 100000 samples | 1.6e-3 | 6.3 ms |
<!-- end -->

The linearization takes the noise at the mean value, which goes to zero here, and is wrong by a factor of thirty. A pendulum with noise has no closed set of degree three; the call says so and gives no
number.

## 12. Random mixtures

The mean conductivity of pictures of 6 x 6 random pixels with contrast 20, with 1, 2, 4 and 8 cells per pixel:

<!-- table: mixtures -->
| Sampling | Pieces | Mean conductivity | Time |
|---|---:|---:|---:|
| several grids | 600 + 80 + 20 + 8 | 4.77 ± 0.08 | 28 s |
| finest grid only | 32 | 4.88 ± 0.28 | 23 s |
<!-- end -->

The coarse grid is wrong by some percent but carries nearly all of the scatter, so most pictures are calculated on it. For the same accuracy sampling on the finest grid
alone would need ten times as many cells.

## Limits of these comparisons

- One machine, one implementation of every simpler method, and few problems per question. The table shows tendencies and no ranking.
- The simpler methods were written for this comparison, except for SciPy's `expm`, the usual filter, design points and the linearized predictor, which are used as they are.
- No comparison with other packages for these tasks was made.
