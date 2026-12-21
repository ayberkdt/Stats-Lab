# ADR-0612: Fuel bounds for corrections after fixes, and for all six coordinates

- Status: Accepted
- Date: 2026-12-21

## Context

The bounds of ADR-0611 are for corrections at any time, for the growing coordinate alone, and for the given
coefficients of the orbit. A journal paper needs a bound that starts from the equations of motion, a floor that
depends on the accuracy, the periodic problem with a smallest impulse, and a comparison under equal conditions. The
earlier comparison called its densest chances hourly although they came every 1/300 of a revolution.

## Decision

The study works in discrete time: a fix every hour, corrections at given fixes ([EQ-AERO-SKFIX-001]).
In this form the whole stochastic argument fits into Lean and Ito's formula is not needed.

- `benchmarks/station_keeping_verified_orbit.py` encloses one L2 halo orbit, its multiplier, the filter and the
  coefficients by ball arithmetic and checks both bounds there.
- `benchmarks/station_keeping_periodic_impulses.py` solves the periodic impulse problem and checks a floor.
- `benchmarks/station_keeping_frontier.py` trains a price process for the floor with all coordinates, and a rule.
- `benchmarks/station_keeping_fair.py`, `..._family.py`, `..._ephemeris.py` and `..._convergence.py` hold the comparison,
  the orbit family, the ephemeris model and the refinements.

Everything stays in `benchmarks`. No public function is added, because the study needs SciPy, PyTorch and
python-flint, and because the interface of a design tool is a separate question.

## Evidence

The documents and their gates are listed in `docs/research/certified-fuel-floor/JGCD_SUBMISSION_READINESS.md`.

- Least fuel of the growing mode on the L2 halo with hourly corrections: between 0.746938 and 0.749340 m/s per year,
  from the equations of motion to the bound.
- With one chance per day and smallest impulses up to 30 mm/s the floor and the flown rule differ by 0.0 to 3.4 %. The smallest impulse limits the size of the vector, so a tilted impulse makes smaller moves.
- Between 1 and 10 km RMS the floor for all coordinates and the best rule differ by a few to about ten per cent.

## Consequences

- "Certified" is used for the L2 halo without limits only. The bounds with a smallest impulse are checked in double
  precision. The floor with accuracy is statistical.
- The conclusions of the earlier comparison are replaced; its labels are corrected.
- Two signs in the written proof of the ceiling of ADR-0611 were wrong and are corrected. No number changes.
- The floor with accuracy could not be made for the orbit near the Moon.
