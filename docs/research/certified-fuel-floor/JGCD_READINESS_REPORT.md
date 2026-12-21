# Readiness for a journal paper

> Replaced by [JGCD_SUBMISSION_READINESS.md](JGCD_SUBMISSION_READINESS.md). Kept as the record of the earlier state.

State of 21 December 2026, branch `codex/jgcd-fuel-certificates`.

| Gate | Status | Reason |
| --- | --- | --- |
| 1 Mathematical correctness and novelty | Partially passed | Proofs are written and their algebra is in Lean. Ito's formula and the class of rules are not formal. Renault and Scheeres 2003, Gustafson and Scheeres 2009 and four works on singular control could not be read |
| 2 Certification of the continuous problem | Partially passed | Exact for given coefficients and intervals of them, gaps of 0.5 to 4.1 %. The integration of the orbit is not enclosed |
| 3 Operational impulse control | Partially passed | Smallest impulse and fixed cost solved for constant coefficients. Regular times only within one family of rules; nothing for periodic coefficients |
| 4 All coordinates and baselines | Partially passed | Seven kinds of rules on three orbits, with their weak points. No floor for a required accuracy; the predictive controller is a simple one; no near-rectilinear family |
| 5 High-fidelity robustness | Failed | Not done. Only the circular three-body problem with 3 % random errors of execution |
| 6 Publication readiness | Failed | Follows from gates 1 and 5 |

**The work is not ready for submission.**

## What a paper could rest on

1. A fuel floor over all adapted rules for an unstable periodic orbit with navigation errors, with
   an exact check.
2. The deferral lemma and the point at which it fails.
3. The price of real impulses, with one number that decides: `m / u`.
4. The part across: fuel at most `√(1 + θ²)` times higher, position error six times smaller on the
   L2 halo, and less fuel than a regulator if corrections can be frequent.

The honest message for a designer is mixed. For the halo orbits studied a well-tuned regulator with
frequent corrections is within about 25 % of the floor at 3 km. The floor shows that no cleverer
rule can gain more than that.

## Before a submission, in this order

1. Read the closed papers, first Renault and Scheeres 2003 (library access needed).
2. Enclose the integration of the orbit and the variational equations.
3. A review of the stochastic proofs by a specialist in singular control.
4. An ephemeris model with radiation pressure, biases and a thruster schedule for one halo orbit.
5. A family of near-rectilinear orbits; there the near-Moon result suggests a different answer.
6. A floor for all coordinates at a required accuracy, or a clear statement that none is known.

## Assumptions of the program that a reader must know

One real growing mode; white innovations; linear dynamics for the theory; coefficients known in
advance; no constraint on the deviation for the ceilings.
