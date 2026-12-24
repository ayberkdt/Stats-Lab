# ADR-0659: Barrier functions, bounds for noisy systems and safety filters

- Status: Accepted
- Date: 2026-12-25
- Builds on: ADR-0623, ADR-0657

## Context

Reachable sets cover a finite time. A function that separates the system from unsafe states covers all times and all
disturbances at once. `dynamics` already finds Lyapunov functions with proofs in rational arithmetic, and the same
tools can prove the conditions of such a function.

## Decision

1. `find_barrier` searches for a polynomial and proves three conditions, each with its own certificate.
   `BarrierCertificate.verify` compares the certificates with the system of the user and checks them with fractions.
2. The rate condition is `B' + k B <= 0` with a number `k` that is tried or given. The usual condition `k = 0` failed for every
   system with an equilibrium in the region, because the matrices are singular there.
3. `contained=True` also proves that no solution leaves the region where the rate was examined. Only then the
   statement holds for all times, and `holds_for_all_times` says so.
4. Unknown inputs are extra variables. They may change at any time.
5. `bound_reach_probability` minimizes a bound for a noisy system and proves it. Functions of lower degree are tried as
   well, so a higher degree never makes the bound worse.
6. The program that finds Lyapunov functions and the one for barriers are now the same.
7. `SafetyFilter` changes the input of any controller as little as needed. It is a feedback and not a proof: it assumes that the
   input changes continuously. An unknown vector is taken into account in every derivative of a limit, not only in the last
   one: a wind that moves a cart would otherwise push it through a wall that only an acceleration can avoid.

## Measurements

- Published example with two states: found with degree 2 to 6 in 0.2 to 4 s in the region with the radius three.
- Docking with an unknown acceleration: degree 4, proved for all times in 2.5 s.
- 100 random systems with quadratic terms whose simulated solutions enter the unsafe disc: none was certified. Of 56 others
  51 were certified with degree 4, each in 0.6 to 3.7 s.
- Noisy system `dx = -x dt + dW/2`, limit one, start within 0.1, time one: the bound falls from 0.24 (degree 2) to
  0.078 (degree 6). The exact probability is 0.0095. The bound is valid but not sharp.
- 30 random processes with a cubic drift against a parabolic equation on a grid: no bound of degree 4 was below the
  probability; in the median it was four times as large, in the worst case 156 times.
- 210 random filters for two inputs and up to three limits against all corners and projections: no difference beyond `1e-7`.
- Chaser that is commanded through a target: with the filter the distance stays above 0.99 of the limit with steps of
  0.01, without it falls below 0.6.
- Cart with an unknown speed of 0.1 towards a wall and an acceleration as the input: it stops at the wall. With a filter
  that takes the speed into account in the last derivative only, it passed the wall.
- Lean proofs of both statements about barriers for discrete time: `formal/StatsLabFormal/SetsAndGroups.lean`. The step to continuous time is on paper.

## Consequences

- No result does not mean that the unsafe states are reached.
- The size of the programs grows quickly: two states with degree 6 or three with degree 4 are practical, four states with two
  unknown inputs are not in pure Python.
- The bound for noisy systems can be far too large. If the exact number matters, `dynamics.stochastic` computes it on a grid.
