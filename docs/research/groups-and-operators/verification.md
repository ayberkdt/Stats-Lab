# Lie groups and operators: verification

What was measured, against the targets of section 4 of the [audit](README.md). The targets were fixed before
the code and have not been changed. A reference shares no code with the method. "Statistical" means that a statement
holds for the random problems that were drawn.

Run it again with `PYTHONPATH=src:. python -m tools.groups_campaign --seed 1` (needs NumPy, SciPy and mpmath, about 40 minutes on
one core). `--part` selects one row, another `--seed` draws other problems.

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
| Proofs of safety, worst forces, tubes | `safety` | 40 pendulums, 100 linear systems, 20 oscillators | 738 | 0 | none was fixed |
| Bounds under noise, filters for inputs | `noise` | 30 processes, 210 filters | 270 | 0 | none was fixed |
| Diffusion equations with noise | `fields` | 100 fields, 50 data sets, 10 reactions | 260 | 0 | none was fixed |
| Conserved quantities and symmetries | `conserved` | 25 systems from the literature, 9 algebras, 50 matrices with known blocks | 160 | 0 | met |
| Koopman predictors with inputs | `predictions` | 300 solutions of 5 systems, 100 closed loops with 1,500 steps | 12,854 | 0 | met |
| Closed sets of observables | `models` | 100 linear systems in other coordinates, 70 processes with noise | 790 | 0 | met |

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
- **Growth.** The bounds enclose the reference in all cases, with a relative width of `1e-3`, which is the tolerance that was
  asked for.

## Targets that were missed

- **Densities with 4,096 equal cells.** The target asked for a proved width of at most `1e-2`. It was missed for 22 of 41
  maps, because the density jumps inside of cells. With cells that end at the jumps the width is met for all of them.
  Both variants are in the interface, and [ADR-0648](../../adr/ADR-0648-proved-invariant-densities.md) names the difference.
- **Means**, by the letter, see above.

## Errors that the comparisons found

- The proof that a point belongs to a set with many conditions repaired some of them and broke others by a rounding
  error. Three of four points near the border stayed undecided. Now all are decided (ADR-0656).
- The safety filter took an unknown vector into account in the last derivative of a limit only. A cart with an unknown
  speed passed the wall. The review of the formula found it before the comparison did (ADR-0659).
- The test for a zero of a function between two samples missed short visits of an unsafe corner. The witness is now
  searched between the samples as well (ADR-0657).

## Limits of the comparisons

- Random problems are small: matrices up to 60 rows, algebras up to 6 dimensions in other bases, networks up to 7 nodes.
  Larger cases are in the benchmarks and guides, without a reference of the same strength.
- References in double precision (SciPy, HiGHS) decide up to their own error; the room that was given for it is in the code
  of every part.
- A run without a violation is evidence, not a proof. What is proved is said in the interface of each method.
