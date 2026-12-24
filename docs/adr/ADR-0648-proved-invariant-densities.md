# ADR-0648: Invariant densities of expanding maps with proof

- Status: Accepted
- Date: 2026-12-24
- Builds on: ADR-0593, ADR-0600

## Context

The long-time law of a chaotic map is usually shown as a histogram of a computed orbit. Rounding changes
such orbits: `x -> 2 x mod 1` ends at zero after 55 steps. The method of Ulam replaces the transfer operator
by a matrix. Rigorous versions exist in the literature; they bound the error of the matrix before
the computation.

## Decision

1. `ExpandingMap` holds the branches with proved bounds of their slopes. Cuts at irrational numbers are
   intervals; `ExpandingMap.folded` finds them.
2. The proof is after the computation: with any approximate density `g`, the error is `(1 - L)^(-1) (L g - g)`.
   The norm of the inverse on functions with mean zero comes from the inequality of Lasota and Yorke and a
   matrix of Ulam on a **coarse** grid. So accuracy depends on `g` alone.
3. Some steps are taken before the coarse grid is used. Spikes of the remainder are forgotten in these
   steps, and only its mean size counts.
4. Three kinds of `g`: one polynomial if all branches cover the interval; polynomials on pieces that end at
   the computed jumps otherwise; step functions on equal cells on request.
5. Derived results are enclosed too: probabilities, mean values, the exponent of Lyapunov, and the variance
   of time averages, which gives the standard error of a long simulation.
6. All arithmetic of the bounds uses intervals, so the results are called proved.

## Measurements

The target, fixed before the code, was a width of at most `1e-2` with 4,096 intervals.

`tools/groups_campaign.py --part densities`, 40 random piecewise linear maps with exact densities in
fractions, and three maps of the circle with the density of Poisson:

| | equal cells, 4,096 | pieces at the jumps |
|---|---|---|
| Enclosures that miss the exact value | 0 | 0 |
| Refused (no mixing, or too slow) | 2 | 2 |
| Largest width, median | 1.2e-2 | 1e-10 |
| Largest width, worst case | 8.0e-2 | 4.3e-3 |
| Wider than `1e-2` | **22 of 41** | 0 of 38 |

With equal cells the target of the width is **missed** for more than half of the maps: those with slopes
near 1.3 forget slowly, and the bound grows with the number of steps. This result led to decision 4. The
target stays as it was; the method that meets it is the default.

- `2 x + x (1 - x)/2 mod 1`: error of the density `2e-13`; the exponent of Lyapunov lies in an interval of the
  width `1.3e-13` around `0.6576617800066`. Collocation with 45 digits in another program gives
  `0.65766178000659767754`.
- `1.7 x mod 1`, 87 pieces: error `7e-11` instead of `4e-3`; 5 s.

## Consequences

- Maps with finitely many branches and slopes above one only. Intermittent and quadratic maps are
  refused.
- If the density jumps, its enclosure at a point is wide, because the point may lie on either side of a jump.
  Probabilities are narrow.
