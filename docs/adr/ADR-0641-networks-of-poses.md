# ADR-0641: Networks of attitudes and poses with a proof of the best solution

- Status: Accepted
- Date: 2026-12-24
- Builds on: ADR-0639, ADR-0640

## Context

Relative measurements of attitudes and poses form networks. The most likely absolute poses are the
minimum of a function with many local minima. Programs return the nearest one, and the user cannot
tell whether it is the right one.

For errors of the same size in all directions, Rosen and others showed that the dual problem of a
relaxation gives a certificate. The published programs evaluate it in floating point with a tolerance:
"the smallest eigenvalue is not much below zero". This is an estimate, not a proof.

## Decision

1. `synchronize` finds the most likely attitudes or poses and returns a lower bound for all choices of
   poses. The bound is computed with intervals, including the matrix of the problem, the rotations of
   the normalized quaternions and the proof that a matrix has no negative eigenvalue
   ([EQ-VER-LIN-002]). It is called proved.
2. The cost is minus two times the log-likelihood with standard deviations as input, so its size has a
   meaning: a gap of 0.01 is half a percent of the likelihood. `is_optimal` uses this number.
3. A second proof bounds the distance of all other solutions with the same cost. `radius` is infinite if
   this proof fails.
4. If the first bound does not meet the cost, the problem is solved with four and five rows. The better
   of all bounds and the better of all solutions are returned. The gap is always reported.
5. `adjust_poses` is the general method: every group, full covariances, prior laws, a loss for wrong
   links, sparse factorization, laws of single and of relative poses. It has no proof and says so.
6. Both start from the smallest eigenvectors of the matrix of all measured attitudes, computed with a
   sparse factorization.

## Measurements

| Network | links | error of an angle | gap | radius | time |
|---|---|---|---|---|---|
| 25 attitudes | 49 | 0.05 rad | `2e-6` | 0.05 degrees | 0.3 s |
| 25 attitudes | 49 | 0.5 rad | `2e-8` | 0.05 degrees | 0.4 s |
| 50 attitudes | 109 | 0.1 rad | `5e-6` | 0.14 degrees | 1.1 s |
| 25 poses | 49 | 0.05 rad | `1e-4` | 0.2 degrees | 0.5 s |
| 25 poses | 49 | 0.5 rad | 4.4 (cost 119) | none | 10 s |
| 50 poses | 109 | 0.1 rad | `2e-3` (cost 364) | 0.6 degrees | 1.5 s |

The gaps of the solved problems come from rounding errors only. For poses with errors of half a radian
the relaxation has a real gap; the call says that no proof was found. The result of the campaign with
500 problems is in `docs/research/groups-and-operators/verification.md`.

`adjust_poses`: 200 poses with 259 links in 3 seconds; 40 poses with 59 links in half a second. Two
wrong links among 59 get weights below `3e-4`, all others stay above 0.4.

## Consequences

- The matrices of `synchronize` are dense. About 100 nodes are practical in pure Python.
- The proof is about the numbers that were given. If the deviations are wrong or a link is wrong, the
  proved solution is the best one for wrong data. The p-value of the cost tells that.
