# ADR-0658: Invariant sets of disturbed linear systems with proof

- Status: Accepted
- Date: 2026-12-25
- Builds on: ADR-0656, ADR-0650

## Context

Two sets are needed for a controller with limits: where disturbances keep the state in the long run, and from where
the limits are never broken. The usual construction of the first one scales a finite sum of images. It needs a
disturbance set with interior points, but a disturbance often acts on one state only.

## Decision

1. `smallest_invariant_set` adds a ball in the norm of a Lyapunov function to the finite sum. This works for flat
   disturbances and for sets that do not contain zero.
2. The proof includes the rounding of the powers of the matrix and of the ball. If it fails, there is an error and no set.
3. `excess` bounds how much larger the set is than the smallest one.
4. `largest_invariant_region` looks ahead step by step until no new inequality appears. Every level is reduced by a share
   of `1e-12`, because at the border the comparison would otherwise be an equality.

## Measurements

- 60 random systems with one to five states and flat disturbances against sums of 1,500 terms: the set lies between the
  sum and the sum plus the excess, and one more step never leaves it.
- System with the eigenvalues 0 and 0.6: 17 terms for a tolerance of `1e-3`, reach 0.40006 against 0.4, 3 ms.
- Region with limits for two states and an input: 3,000 random points are classified as by following the worst
  disturbance for 60 steps.
- Lean proof that a ball with `m + q r <= r` is never left and holds the sum of all later effects: `formal/StatsLabFormal/SetsAndGroups.lean`.

## Consequences

- Only linear systems with constant matrices. For polynomial systems see ADR-0659.
- The largest region needs bounds for all states.
