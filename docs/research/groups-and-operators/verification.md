# Lie groups and operators: verification

What was measured, against the targets of section 4 of the [audit](README.md). The targets were fixed before
the code and have not been changed. A reference shares no code with the method. "Statistical" means that a statement
holds for the random problems that were drawn.

Run it again with `PYTHONPATH=src:. python -m tools.groups_campaign --seed 1` (needs NumPy, SciPy, mpmath and GUDHI, about two and three quarter hours on
one core, one of them for the sets in space). `--part` selects one row, another `--seed` draws other problems.

## Results

| Class of problem | Part | Problems | Checks | Violations | Target |
|---|---|---|---|---|---|
| Structure of Lie algebras | `algebras` | 54 algebras from tables, 36 of them in 200 other bases each | 7,254 | 0 | met |
| Baker-Campbell-Hausdorff | `series` | 3 exact logarithms of 11 rows, 1,000 pairs from 7 algebras | 1,003 | 0 | met |
| Group operations, cut locus | `maps` | 2,000 vectors for each of 5 groups, 2,000 half turns | 54,000 | 0 | met |
| Intrinsic means | `means` | 500 random sets, 250 symmetric ones | 7,330 | 0 | **met in its sense, not by the letter** |
| Harmonic analysis on SO(3) | `harmonic` | 40 functions up to degree 32, 10 products | 430 | 0 | met |
| Directional laws | `directions` | 103 of each of 3 laws, concentrations 0 to `1e6` | 515 | 0 | met |
| Covariance of products | `products` | 2 pairs, exact answers up to degree 60 | 4 | 0 | met |
| Filters on groups | `filters` | 200 runs for attitudes and for poses, 200 pairs of flights | 202 | 0 | met |
| Global attitude and rotation averaging | `networks` | 500 networks, 4 searches each | 4,268 | 0 | met |
| Controllability and observability | tests | 22 systems with known answers and 30 linear ones in `tests/test_control_structure.py` | 52 | 0 | met |
| Functions of matrices | `functions` | 500 matrices of 6 kinds | 500 | 0 | met |
| `exp(A) v` | `actions` | 500 | 501 | 0 | met |
| Pseudospectra and growth | `growth` | 300 | 300 | 0 | met |
| Koopman operators | `koopman` | 200 systems | 1,298 | 0 | met |
| Rates of reversible diffusions | `rates` | 70 | 93 | 0 | met |
| Densities of expanding maps | `densities` | 40 random maps, 3 smooth ones | 528 | 0 | **width missed with equal cells**, met with pieces |
| Carleman linearization | `carleman` | 300 systems, 28 refusals | 300 | 0 | met |
| Matrix equations | `equations` | 200 systems, 2 plates with 10,000 states | 2,785 | 0 | met |
| Balanced truncation | `reduction` | 200 systems, 50 of them sparse | 874 | 0 | met |
| Integral equations and laws from them | `integrals` | 120 kernels, 150 with a memory, 120 energies, 120 first passages, 3 laws of Tracy and Widom | 3,171 | 0 | met |
| Barrier certificates | `barriers` | 100 systems that reach unsafe states, 56 others | 258 | 0 | met |
| Convex, invariant and controllable sets | `sets` | 150 pairs of polyhedra, 75 + 30 invariant sets, 37 target sets | 5,938 | 0 | none was fixed |
| States from which limits can be kept | `keeping`, `sharpness` | 120 systems with known answers, 349,000 cells, 1,200 closed loops; 6 fine grids | 2,532 | 0 | met |
| Least times to a target | `arrivals` | 20 carts and 20 boats, 1,000 states | 3,385 | 0 | met |
| Proofs of safety, worst forces, tubes | `safety` | 40 pendulums, 100 linear systems, 20 oscillators | 738 | 0 | none was fixed |
| Bounds under noise, filters for inputs | `noise` | 30 processes, 210 filters | 270 | 0 | none was fixed |
| Diffusion equations with noise | `fields` | 100 fields, 50 data sets, 10 reactions | 260 | 0 | none was fixed |
| Conserved quantities and symmetries | `conserved` | 25 systems from the literature, 9 algebras, 50 matrices with known blocks | 160 | 0 | met |
| Koopman predictors with inputs | `predictions` | 300 solutions of 5 systems, 100 closed loops with 1,500 steps | 12,854 | 0 | met |
| Closed sets of observables | `models` | 100 linear systems in other coordinates, 70 processes with noise | 790 | 0 | met |
| Steering with brackets | `steering` | 6 systems with 100 pairs of start and goal each | 606 | 0 | met: all 600 goals reached within `1e-11` |
| Topology of sets of parameters | `topology` | 100 sets in the plane, 100 in space, with known parts, tunnels and cavities | 200 | 0 | met: 194 of 200 decided |
| Features of level sets and of points | `features` | 100 pictures and 100 clouds against GUDHI, distances of diagrams | 525 | 0 | none was fixed |
| Separate regions of an event | `regions` | 60 events with known regions | 300 | 0 | none was fixed |
| Modes of a sample | `modes` | 5 laws with one mode, 200 samples each; two groups, 150 samples | 10 | 0 | **met in its sense, not by the letter** |
| Effective properties of periodic media | `media` | 100 media, 3 potentials with 20,000 particles, 3 smooth media | 206 | 0 | met |
| Subspaces, models that depend on parameters | `subspaces` | 200 pairs of spaces, 150 parameters of rods, 100 families of fixed parts | 1,353 | 0 | **met with enough given models, missed with few** |
| Fractional derivatives, memory as states | `memory` | 1,803 values, 100 equations, 100 memories and systems with them | 2,203 | 0 | met, except for one value: `4e-12` in place of `1e-12` |

## Numbers behind the table

- **Maps of the groups.** Largest error `1.5e-15` relative to the size of the result, for angles from `1e-300` to
  `pi - 1e-9`; the target was `1e-14`. The reference works with integers of 260 binary digits.
- **Series of brackets.** The proved bound of the rest is 310 times the rest in the median.
- **Means.** 354 of 500 sets were called unique. The target asked that 20 other starting points end in the same mean. Of
  7,080 starts 6,235 did; the other 845 ended in a local mean that is worse. No start ever found a better mean. The
  word "unique" is about the best mean, and that claim never failed. Whoever starts a plain iteration somewhere can
  still end elsewhere.
- **Laws of directions.** Largest relative error of a constant `5.5e-15`, of a second moment `5.0e-14`.
- **Products of uncertain rotations.** Between the spreads 0.2 and 0.14 the error of the second-order formula falls with the
  exponents 4.00 and 4.05, that of the fourth-order formula with 5.98 and 6.06.
- **Filters.** Mean normalized error per coordinate 0.98 for attitudes and 0.97 for poses, inside of the 99 % interval. The
  linear equation of the error holds within `9.7e-15`.
- **Networks.** For 442 of 500 the best solution was proved, for 58 the gap was reported. No search found a better one.
- **Functions of matrices.** Largest error 3.1 times `n` times the condition times `2^-53`; the target was 50.
- **`exp(A) v`.** The bound is 1.12 times the error in the median and at most 9.6 times; the target was 100 in the median.
- **Conserved quantities.** All 76 quantities of 25 systems are constant within `1e-37` along solutions with 40 digits; the
  target was 30 digits.
- **Exact models.** The largest error of a predicted state was `9e-17` of its size, always below the proved bound; the
  target was `1e-10`.
- **Lifted models with inputs.** The radius of a tube is 7 times the error in the median for degree 1, 11 times for degree 3 and 43
  times for degree 5. In closed loops the state came within `6e-4` of a limit and never crossed one while a guarantee was given.
- **Regions of safety.** Undecided with 512 cells per state: 0.8 to 2.4 % for five systems, with three states and 64 cells 7.5 %; the targets were 5 % and 20 %. In 48,000
  decisions with random forces no limit was passed. The two bounds of a least time are far apart, by half of the time in the median with 64 cells, but contain it always.
- **Steering.** A plan needs 24 to 49 integrations in the median, at most 1,100 for a car. The largest distance from a goal was
  `9.9e-12`; the target was `1e-9`.
- **Topology.** No number of parts, tunnels or cavities was wrong. In the plane all sets were decided with at most 9,200 cells. In space 94 of 100 were
  decided, with 90,000 cells in the median. The other six were reported as undecided.
- **Modes.** The test at the level 5 % found a false second mode in 13 of 200 samples of a uniform law, in 1 of an exponential law and in none of the normal,
  triangular and Student samples. The target asked for the binomial range of 3 to 18. Fewer false modes are no error of a test that has to
  hold for all laws, but they show that it is careful for most of them.
- **Media.** Smooth media with contrast 10 have a gap of 0.08 to 0.33 % on 128 x 128 cells; the target was 1 %. Simulated particles spread 1 to 2 % faster than
  calculated, which is within the error of their time steps and numbers.
- **Models that depend on parameters.** The interpolated model beat the nearest given one for 50, 49 and 50 of 50 parameters with 5, 9 and 25 given
  models, and for 23 and 34 of 50 with fewer. In the last case 13 models were refused as unstable. The target of 90 % is a statement about
  the number of given models as much as about the method. The bounds of the common space are 1.4 to 1.8 times the error.
- **Memory.** The value above the target belongs to an argument for which the function itself changes by that much when the last digit of
  the argument changes. The largest error of a solution was `5.5e-9`, with the target `1e-8`. The bound of a memory is at most 1.23 times its error.
- **Growth.** The bounds enclose the reference in all cases, with a relative width of `1e-3`, which is the tolerance that was
  asked for.

## Targets that were missed

- **Densities with 4,096 equal cells.** The target asked for a proved width of at most `1e-2`. It was missed for 22 of 41
  maps, because the density jumps inside of cells. With cells that end at the jumps the width is met for all of them.
  Both variants are in the interface, and [ADR-0648](../../adr/ADR-0648-proved-invariant-densities.md) names the difference.
- **Means** and **modes**, by the letter, see above.
- **Interpolated models** with few given ones, and **one value** of the function of Mittag-Leffler, see above.

## Errors that comparisons and trials found

- The proof that a point belongs to a set with many conditions repaired some of them and broke others by a rounding
  error. Three of four points near the border stayed undecided. Now all are decided (ADR-0656).
- The safety filter took an unknown vector into account in the last derivative of a limit only. A cart with an unknown
  speed passed the wall. The review of the formula found it before the comparison did (ADR-0659).
- The common space for all parameters gave no advantage over a new reduction. Tables for sums of fixed parts were added (ADR-0669).
- The estimate of the noise of a sampled derivative took a first sample that happens to be zero for an exact one (ADR-0668).
- About thirty functions gave an answer although a number was infinite or missing or a list had the wrong length. One of them returned
  a negative variance for a negative time. 267 calls were made 3,186 times with one wrong number each; the table of `tests/test_wrong_numbers.py` keeps
  111 of them and five calls of older functions (ADR-0671).
- The test for a zero of a function between two samples missed short visits of an unsafe corner. The witness is now
  searched between the samples as well (ADR-0657).

## Limits of the comparisons

- Random problems are small: matrices up to 60 rows, algebras up to 6 dimensions in other bases, networks up to 7 nodes.
  Larger cases are in the benchmarks and guides, without a reference of the same strength.
- References in double precision (SciPy, HiGHS) decide up to their own error; the room that was given for it is in the code
  of every part.
- A run without a violation is evidence, not a proof. What is proved is said in the interface of each method.
