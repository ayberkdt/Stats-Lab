# ADR-0609: Bounds of the fuel along an orbit

- Status: Accepted
- Date: 2026-12-21

## Context

ADR-0608 gives the least fuel that holds an unstable point. Along an orbit the growth
`l`, the random walk of the estimate `s` and the effect of a correction `c` change with the
place. ADR-0608 could only insert the largest effect, and a dynamic programme showed
that this bound is far from the truth.

## Decision

`uncertis.engineering.aerospace.station_keeping_bounds.orbit_correction_bounds` returns a
lower and an upper bound of the mean velocity change for an orbit that is cut into
parts, and the rule that attains the upper one ([EQ-AERO-SKBOUND-001]). Both bounds hold
for each number of cells: the lower one uses values of the price from below, the upper
one from above. No optimisation is run.

## Argument

The full proofs are in `docs/research/certified-fuel-floor/README.md`. The steps are:

1. *One function describes every orbit.* Let `h' = 2 l h - s^2` with the period of the orbit.
   For `x = z / sqrt(2 h)` and the clock `dT = s^2 / (2 h) dt` the deviation obeys
   `dx = x dT + dW + g dU` with `g = c / sqrt(2 h)`, and one period of the clock is the
   growth over one revolution (Lean: `size_period`, `size_pos`, `scaled_mode`,
   `clock_total`).
2. *Corrections wait.* A correction made `u` later acts `g(T + u) exp(-u)` as much. Only the
   largest such value, `G(T)`, counts: the least fuel for `g` and for `G` is the same.
3. *From below.* For a price `w <= 1 / G` that falls no faster than `exp(-T)`, the function
   `w V` with the cost function `V` of ADR-0608 bounds the fuel by
   `b mean(w) - V(b) mean(max(-w', 0))` (Lean: `dual_ge`, `envelope_lag`). The best such
   price is `1 / G` with all peaks narrower than `V(b) / b = 0.6575` cut off.
4. *From above.* Reflection at the constant edge `b` of the scaled deviation costs
   `b mean(1 / G)`.

Consequences, for every orbit: in the limit of many cells the two bounds differ by a factor of
at most `1 / (1 - V(b) / b) = 2.92` (`universal`); for a short period `P` the least fuel lies between
`b / max g` and `exp(P)` times that (`envelope_bounds`); for slow changes the gap falls as
fast as `1 / P`.

## Status of the result

Proposals for steps 1 and 3, with the price `1 / g`, came with the task from the owner of the
project. The deferral, the envelope, the best price, the universal factor and the explicit
rates were added here. Known: linear programmes over occupation measures for singular
control with constant coefficients [REF-KURTZ-STOCKBRIDGE-2017], reflection as the best
control for a class of diffusions [REF-ALVAREZ-2018], and gain functions that tell where on
a halo orbit a correction acts best [REF-SIMO-ETAL-1987]. No bound of the fuel for
periodic coefficients was found. Potentially novel; literature verification is
incomplete.

## Evidence

`benchmarks/station_keeping_bounds.py`, results in `benchmarks/results/`:

- For a response that swings by 50 % the least fuel from an obstacle problem lies between
  the bounds for seven periods from 0.25 to 12 e-folding times. A linear programme with a
  bound of its interpolation error comes within 2 % of the least fuel from below.
- Six orbits of the restricted three-body problem. For corrections in the best direction the
  two bounds agree within 1 % on five of them.
- Earth-Moon L2 halo, full equations, filter for six coordinates, one year, 40 ships: the
  rule needs 0.757 ± 0.010 m/s, the bounds are 0.748 and 0.751. L1 halo: 1.124 ± 0.013
  against 1.104 and 1.108.
- Orbit of 6.6 days that passes 3,250 km from the centre of the Moon. With errors of 3 % of
  the assumed sensor and with corrections that keep the energy, the rule needs 0.292 ± 0.007
  in scaled units, the bounds are 0.257 and 0.296, a constant band needs 0.461 and one
  correction to zero per revolution 0.403.

## What failed

- Corrections in the best direction close to the Moon would need less than half of the fuel by
  the linear bound (0.094 to 0.138). In the full equations they lose 13 of 40 ships even at
  3 % of the errors, because they change the energy and with it the period. The expectation
  of the first probe, that a better place halves the fuel there, is refuted.
- With the full errors of the assumed sensor (1 km, 1 cm/s, hourly) the linear theory does
  not describe that orbit: the rule needs 2.3 m/s a year instead of 0.3. It loses no ship; the
  other rules lose 25 to 40 of 40.

- An independent review found that the first version of the code, not yet published, returned a
  lower bound above the least fuel for orbits with parts in which the deviation shrinks, if
  the cells were coarse: 2.57 against 1.58 in one case. It ignored that a correction may wait
  within its own cell. The code was corrected; three such cases are now a
  test, with least costs from the benchmark. The orbits
  above changed by less than 0.1 %.

## Consequences

- The bounds judge an orbit in a design study without a simulation. Where they are close
  together, better rules cannot save fuel within the assumptions.
- Corrections that keep the energy cost 17 to 33 % more on the five orbits far from the
  Moon and about 2.4 times as much on the one that passes near it. They are needed there.
- A ship that follows the orbit and not a timetable does not need them on the halo orbits that
  were flown.

## Not decided here

- The least fuel itself in closed form, and whether it always rises with the period.
- The other modes, a smallest impulse, errors of execution, correlated errors.
- Orbits with two growing modes. The function treats one.
