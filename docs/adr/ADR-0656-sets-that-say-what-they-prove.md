# ADR-0656: Sets that say what they prove

- Status: Accepted
- Date: 2026-12-25
- Builds on: ADR-0619, ADR-0620

## Context

`numerics.verified` has boxes, affine forms, zonotopes and Taylor models. A zonotope cannot be cut: the
intersection with a half-space or with another zonotope is no zonotope. Limits of inputs, measurements and
conditions need intersections. Programs for reachability often return sets without saying whether they are
exact, too large or too small.

## Decision

1. A new package `numerics.sets` in layer 0. Zonotopes and Taylor models stay where they are; the latter are the
   polynomial sets of this library.
2. `ConstrainedZonotope` represents any bounded polyhedron. Images, sums, products and intersections are exact.
   Two vectors are added to the usual form: a box for the points and a tolerance for the conditions. Rounding
   errors and reductions go there, so every result contains the exact one without a special class.
3. Support functions come from a small interior point method. Its result is only a proposal: any multipliers
   give a bound, and this bound is evaluated with all rounding errors. Emptiness and membership are answered
   with yes, no, or `None` if neither is proved.
4. Every set carries a `Relation`: exact, outer, inner or heuristic. Operations combine the labels of what goes in.
5. `SumOfImages` keeps sums of different sets unevaluated. This is exact and cheap if only a few directions matter.
6. `Ellipsoid` has outer sums and intersections. A set that a normal law gives is an ellipsoid with the quantile of
   the chi-square law as its size; this is a statement of probability, and the label does not change that.

## Measurements

- 150 random polyhedra in two to four dimensions against HiGHS: support functions of images, sums and
  intersections are never below the reference and at most `1.4e-11` above it. 750 points: all decided, none wrong.
- States near the border of sets with 12 to 15 conditions: in a first version three of four were undecided, because the
  proof repaired some conditions and broke others by a rounding error. Now all conditions that a change breaks are
  repaired as well, and 200 of 200 are decided.
- A reduction to half of the columns and of the conditions widens a set by 28 % in the median and threefold in the worst
  of 444 cases.
- One support function with 15 columns and 6 conditions takes 0.5 ms in pure Python.
- Half-spaces that miss each other by `1e-9` are proved to have no common point.
- A set that is turned a hundred times has a padding below `1e-9`. Without the conversion of the padding into generators
  it had grown to 0.3.
- Lean proofs of the bound from multipliers and of the proof that a set is empty, in exact arithmetic: `formal/StatsLabFormal/SetsAndGroups.lean`.

## Consequences

- A set that touches a limit is not proved to keep it. Limits need a margin of a few rounding errors.
- A point is undecided if it is closer than about `1e-9` to a set that has no extent in this direction, or if it lies on
  such a set. Every set that was computed has a small padding, for which this does not happen.
- The number of generators grows with every sum. `reduced` limits it and changes the label.
- The convex hull of a union and the difference of Minkowski are not available.
