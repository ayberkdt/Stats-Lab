# ADR-0611: Checked certificates of the fuel along an orbit, and impulses that cannot be small

- Status: Accepted
- Date: 2026-12-21

## Context

The bounds of ADR-0609 differ by up to 45 % and are computed in floating point on step
functions. The closer numbers there come from an obstacle problem on a grid and prove
nothing about the continuous problem. The rule also makes about a thousand corrections of
less than a millimetre per second a year, which no thruster can do.

## Decision

`station_keeping_certificate` checks proposals and does not search for them
([EQ-AERO-SKCERT-001]).

- `enclose_scaled_orbit` brings the orbit into scaled form with outward rounding. The
  coefficients can be intervals.
- `certified_fuel_floor` and `certified_fuel_ceiling` take the slope of a trial function,
  piecewise quadratic in time and deviation. They bound its gain on whole cells by
  Bernstein coefficients in rational arithmetic.
- `finite_time_fuel_floor` gives the bound for a finite mission ([EQ-AERO-SKCERT-002]).

The linear programme that finds the proposals stays in the benchmark, since it needs SciPy
and need not be trusted.

`station_keeping_impulses.limited_correction_rate` gives the best rule with a smallest
impulse or a fixed cost of each correction, for constant coefficients
([EQ-AERO-SKIMP-001]).

## Argument

`docs/research/certified-fuel-floor/PERIODIC_CONTROL_PROOFS.md` has the proofs. The algebra is in
Lean (`StationKeepingCertificate.lean`, `StationKeepingImpulse.lean`); the step from the random
process by Ito's formula is not.

## Evidence

- Six orbits, free and energy-neutral corrections: the certified floor and ceiling differ by
  0.5 to 4.1 %. With all coefficients uncertain by 0.1 % the gap of one case grows from
  4.1 to 4.8 %.
- The approximate least fuel of the obstacle problem lies between the bounds or, where the
  gap is below 1 %, within 0.2 % of the ceiling.
- Mutated proposals are refused or give a floor that is still true.
- A dynamic programme over all jumps on a grid agrees with the impulse rule within 0.1 %.

## Consequences

- "Certified" refers to the model with one growing mode and to coefficients within the
  given intervals. The integration of the orbit and of its Floquet vector is not enclosed.
- The enclosures of exp and log assume an error of the platform of at most four units in the
  last place.
- Along an orbit the impulse rule is an estimate.
