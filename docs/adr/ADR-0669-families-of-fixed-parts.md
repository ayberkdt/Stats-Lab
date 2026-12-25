# ADR-0669: Families of fixed parts

- Status: Accepted
- Date: 2026-12-25
- Builds on: ADR-0667

## Context

A comparison after ADR-0667 showed that the recommended way was not worth its preparation. For a plate with 400 temperatures a model from the
common space took 0.5 seconds, and a new balanced truncation took 0.35 seconds with the same accuracy. The bound of the projection needs
a factorization of the large matrix and dozens of solutions, which is as much work as a new reduction.

## Decision

1. `SystemFamily` describes systems whose matrix is a sum of fixed parts with shares that depend on the parameters. Conductivities, stiffnesses,
   heat losses and the speed of a flow enter like this. It can be called like any function that builds a system.
2. `reduce_family` recognizes it and computes all products of residuals once, in the energy norms of the chosen systems. `ModelFamily.at` then
   needs only small matrices.
3. The bound stays a bound. Parts must not add energy, which is proved when the tables are made, and shares of parts with energy must not be
   negative. Otherwise the calls refuse.
4. For systems that are not such sums nothing changes. The guide says that a new reduction is then the better way.

## Measurements

- Plate with fibres, ratios of the conductivities from 1 to 6, models with four states:

  | way | before, 400 states | each | before, 1,600 states | each | median error, 1,600 states | median bound |
  | --- | --- | --- | --- | --- | --- | --- |
  | new balanced truncation | 0 | 0.35 s | 0 | 1.77 s | `2.1e-6` | `2.3e-6` |
  | common space, any matrix | 6.5 s | 0.51 s | 22.6 s | 1.53 s | `2.1e-6` | `9.3e-6` |
  | common space, fixed parts | 7.9 s | 0.24 s | 27.1 s | 0.24 s | `2.1e-6` | `9.7e-6` |
  | interpolated spaces | 1.5 s | 0.02 s | 7.2 s | 0.10 s | `7.5e-6` | none |
  | nearest given model | 1.5 s | 0 | 7.2 s | 0 | `7.6e-4` | none |

  The preparation pays after 73 new ratios for 400 states and after 18 for 1,600.
- 100 random families of 10 to 40 states with up to four parts, a skew part and a mass matrix, three new parameters each: the bound held in all 300
  cases. It was 1.5 times the bound of a new projection in the median. In the worst case it was 490 times as large, for parameters far
  away from both references.

## Consequences

- **The common space is worth its preparation only for many parameters or large systems.** For a few parameters use `balanced_truncation` each time.
- The bound grows with the ratio of the shares. References in the middle of the range keep it small.
- `lift` and `restriction` are the only parts of a result whose cost depends on the size. `columns=False` leaves them out.
- Inputs, outputs and masses that depend on parameters are not covered by the tables.
