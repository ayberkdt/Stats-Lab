# ADR-0600: Frequency sum rule at the equilibria of a rotating gravity field

- Status: Accepted
- Date: 2026-12-21

## Context

Stability at libration points and at the synchronous points of asteroids is
judged from three pairs of eigenvalues computed from a gravity model. The
library had no function for these modes and no check of a computed or
published set that does not repeat the gravity model.

## Decision

`uncertis.engineering.aerospace.relative_equilibria` adds the modes
([EQ-AERO-RELEQ-001]) and the rule that their squared frequencies add up to
`2 |w|^2 + 4 pi G_N rho` ([EQ-AERO-RELEQ-002]), with two uses: the third
frequency from two others, and the local density from three.

The rule is one line of algebra once the characteristic polynomial is
expanded: Poisson's equation fixes the trace of the force Jacobian. The
expansion and the rule are proved in
`formal/StatsLabFormal/EquilibriumFrequencySum.lean` for a spin axis in any
direction, with the bounds it implies at a stable point.

A repeated squared frequency is reported as not stable. The function sees
eigenvalues only and cannot tell a harmless repetition from linear growth.

## Status of the result

Potentially novel for general rotating equilibria; literature verification
incomplete. The special case of nearly circular orbits in an axisymmetric
field is classical, and the rule is the gravitational counterpart of the
Brown-Gabrielse theorem for Penning traps. The searches made and the papers
opened are listed in `docs/research/astrodynamics-theorems/README.md`.

## Consequences

- A set of published frequencies can be tested with the spin rate alone.
  The periods given for Bennu's stable point pass.
- The density use needs frequencies measured inside the mass. With periods
  like those at Bennu, independent errors of 1 % in the three frequencies
  give a density error of about 5 kg/m^3.
- The rule tests consistency only. A wrong gravity model that satisfies
  Laplace's equation also satisfies the rule.
