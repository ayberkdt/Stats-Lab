# ADR-0608: The least fuel that holds an unstable point

- Status: Accepted
- Date: 2026-12-21

## Context

ADR-0601 gives the best interval between corrections that cancel the unstable
component. It says nothing about rules that leave a part of the deviation alone.
ADR-0607 holds a point with the last velocity measurement only and left open what
a filter over all measurements can do. Both questions have one answer: the least
error of knowledge, and the least fuel given that knowledge.

## Decision

`uncertis.engineering.aerospace.station_keeping_floor` adds three functions.

- `unstable_deviation_error` returns the steady error of the best filter for the
  growing part and the intensity of the random walk of its estimate
  ([EQ-AERO-SKFLOOR-001]).
- `least_correction_rate` returns the least mean velocity change per unit time and
  the band that attains it, or the cost of another band ([EQ-AERO-SKFLOOR-002]).
- `scheduled_correction_rate` returns the cost of corrections to zero on a schedule
  ([EQ-AERO-SKFLOOR-003]).

## Argument

Let `z` be the estimate of the growing part, with
`dz = l z dt + s dW + c dU`, where `U` collects the velocity changes in the best
direction. Impulses in other directions change `z` less, so they cannot lower the
bound. The errors of the estimate do not depend on the corrections, which are
known, so `s` does not depend on the rule.

Scale so that `l = s = 1`. Let `D` be the Dawson function, `b = 0.924...` the root of
`2 b D(b) = 1`, and `V` the even function with `V(0) = 0` and slope `V' = 2 b D` in
`[-b, b]` and `V' = sign` outside. Lean proves `|V'| <= 1` (`slope_abs_le`), and
`V'' / 2 + z V' = b` inside the band and `> b` outside (`slope_generator`).
`V''` is continuous, too: `D'(b) = 0`, so it is zero on both sides of the edges (corrected on
2026-12-21; the first version said that it jumps there). So Ito's formula applies, and
the martingale term has mean zero because `V'` is bounded. A correction of size `d`
lowers `V` by at most `d`, also if it is a jump. Hence

`E V(z_T) - V(z_0) >= b T - E(total correction)`.

As `V(z) <= |z|`, every rule with `E|z_T| / T -> 0` needs at least `b` per unit time.
In the original units this is `b s sqrt(l) / c`. The step of this paragraph is not
proved in Lean.

Reflection at `±a` has the stationary density proportional to `exp(z^2)`, and its
correction rate is the density at the edges, `1 / (2 D(a))`. It equals `b` at `a = b`
and is larger elsewhere (`band_eq`, `band_ge`).

For the knowledge: a solution `exp(l t) (x, v)` of `x' = v` has `v = l x`
(`velocity_of_mode`), whatever the forces are. Here `v` is the velocity in the frame
in which the deviation grows, for a libration point the rotating one. A sensor of
inertial velocity sees `v` plus the turn `W` times `x`, which is longer, as the two parts are
perpendicular: at the Earth-Moon point L1 its error is 5 % smaller, so the law is an
upper estimate there. The variance `P` of the estimate settles where
`2 l P + q = J P^2` (`error_fixed`), with `J = 1/r_x^2 + l^2/r_v^2` and `q` the square of the
disturbance.

## Status of the result

Known: station keeping under noise with quadratic costs [REF-FARQUHAR-1968],
[REF-BREAKWELL-1973]; the steady error of a filter for an unstable mode; reflection at
two barriers as the best control of bounded variation with an average cost for a
class of diffusions [REF-ALVAREZ-2018]. The mathematics of the bound is therefore an
instance of known theory or close to it. The closed form for an unstable mode without
a running cost, its use as a floor for station-keeping fuel and the statement that a
velocity sensor at any such point leaves the error `r_v sqrt(2 / l)` were not found
in the sources read. Potentially novel; literature verification is incomplete.

## Evidence

`benchmarks/station_keeping_floor.py`, full circular restricted three-body problem
of the Earth and the Moon, velocity in the rotating frame measured once an hour with
0.15 m/s, one year of which the first fifth is not counted:

- L1: the best band needs 21.03 ± 0.15 m/s against a floor of 20.82; the bands 0.4 and
  2 times as wide need 27.3 and 36.2, corrections to zero at the best interval 31.1
  (law 31.6). Hourly instead of continuous measurements shift these costs by 1 to 2 %.
  The position is known to 4.55 km, as the law says.
- L2: 12.30 ± 0.12 m/s against 12.28.
- The impulses along the best direction drive the oscillations about the point: the
  root mean square distance from L1 is 111 km, and 130 km in the last fifth of the
  year. Tilting each impulse by 0.1 against the estimated oscillation lowers this to
  61 km for 0.5 % more fuel, and by 0.3 to 29 km for 4 %.
- The rule of ADR-0607 with the same sensor costs about 310 m/s a year at L1. It uses two
  measurements in a cycle, the filter 24 in a day, so most of the gain comes from the
  data and not from the rule.
- A dynamic programme over all rules that see the deviation and the time, not only
  bands, finds 0.924 in scaled units.
- If corrections are possible only at equal intervals, a correction to the edge of a
  band still beats one to zero: by 13 % at 0.9 e-folding times and by half at 0.2.

## Consequences

- Correct to the edge, not to zero. With frequent orbit determination the difference
  is large; with one correction per e-folding time it is about 10 %.
- The floor separates what navigation costs from what the rule costs. A rule within a
  few percent of it cannot be improved much by more optimisation, within the
  assumptions of the bound.
- A velocity sensor and a position sensor are worth the same if the errors differ by
  the growth rate. At the Earth-Moon point L1, 1 km corresponds to 7.8 mm/s.

## Not decided here

- Orbits (now ADR-0609): along a halo orbit the response changes with time. The bound with
  the largest response holds. The dynamic programme with a response that swings by
  50 % shows that it is not attained: 0.69, 0.88 and 1.05 for periods of 0.5, 2 and 6
  e-folding times against a bound of 0.62.
- Points with two growing modes. For a growing oscillation see ADR-0610.
- Execution errors, a smallest impulse, errors that are correlated in time. With a fixed
  cost per correction the best rule is no longer reflection.
- The least fuel for a given largest distance, which includes the oscillations. For the
  mean square of the growing part see ADR-0610.
