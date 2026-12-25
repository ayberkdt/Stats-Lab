# ADR-0663: Parts, holes and modes with a proof or a confidence

- Status: Accepted
- Date: 2026-12-25
- Builds on: ADR-0627, ADR-0634, ADR-0656

## Context

Several methods of the library assume that a set is in one piece. A design point stands for one failure region, a sample around
it sees one region, and `find_design_points` finds further ones without saying whether one is missing. Reachable sets and safe
sets are described by one body. Kernel estimates show a number of peaks that depends on the bandwidth. There was no tool that counts
pieces, holes or modes.

## Decision

1. `set_parts` divides a box into cells and decides on each whether the set is empty or in one piece. The proof uses slopes with a
   fixed sign and removes one variable after the other. No point is sampled.
2. `set_shape` adds holes and cavities. Parts of the set, parts of the rest and an alternating sum over cells and sides are
   counted separately; in the plane they must agree, and an error is raised if they do not.
3. If something is not decided, the result says so, and the number of parts is a proved lower bound. There is no guess.
4. `certify_regions` applies this to an event in the space of independent inputs and gives each region two proved bounds of its
   probability. It uses the same laws and masses as `certify_probability`. It belongs to `uq.propagation`, not to
   `engineering.reliability`, because it works on any formula with laws.
5. `function_persistence`, `grid_persistence` and `point_persistence` give the features of all levels. The first one has a proved
   error, and only features that last longer than twice this error are returned by default.
6. `count_modes` gives a lower bound with a confidence that holds for every law and every size of the sample, and a test
   against one mode that is more sensitive. No bandwidth is chosen.

## Measurements

- 200 random bent unions of balls, shells and rings in two and three variables: see
  [verification](../research/groups-and-operators/verification.md) for the numbers.
- 200 random grids and sets of points: all pairs and distances agree with the library GUDHI.
- Three regions of a machine with an absorber: 2,019 cells, 0.4 seconds. A search from the mean values did not converge.
- The radius at which one or two modes become possible agrees with linear programs over all positions of the changes in 240
  small cases, up to the tolerance of the bisection.
- Laws with one mode, 200 samples each: the test gave uniform samples a second mode in 12 cases for 50 and for 200 values, which is
  inside of the range 3 to 18 of a level of 5 %. For four other laws there was at most one case: the test is careful there.

## Consequences

- The effort grows quickly with the number of variables. Two bumps need 75, 892 and 7,293 cells in three, four and five variables.
- Functions whose intervals are wide, such as expanded polynomials of a high degree or products of many factors, need many cells. Two
  hollow rings, bent, turned and multiplied, were not decided with 200,000 cells.
- A cell is divided across its longest side among the directions that matter. Dividing where the function changes most needed twice as
  many cells for bent shells, and dividing always the longest side 300 times as many for a function with two weak variables.
- A zero with a zero slope is never decided. This is a property of the set: any small change makes the number different.
- Independent inputs with four laws only, as for `certify_probability`.
- The test of one mode is calibrated with uniform samples. That this is the hardest case is proved for large samples only.
- Four sources were recorded from memory and are marked as unchecked in the manifest.
