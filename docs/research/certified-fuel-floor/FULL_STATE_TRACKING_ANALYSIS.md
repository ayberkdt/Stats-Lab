# All six coordinates

A growing mode, a shrinking one and four that neither grow nor shrink describe the deviation. The
floor concerns the first only.

## What happens without attention to the others

The band alone lets the four central coordinates wander. The mean square of the position error
grows with time: on the Earth-Moon L2 halo the RMS is 18.5 km over the year and
28.5 km in the last revolution. Two of the four coordinates belong to the shift along the orbit
and to the energy. A change of the energy changes the period, so an error along the orbit builds up
linearly. Near the Moon this dominates: 2269 km in total against 27 km across the orbit.

## A part of each correction for the others

Theorem 8: a part at a right angle to the growing mode's vector `p(t)` leaves this mode alone and
costs in second order only. With `θ = 0.4` the extra fuel is at most 7.7 %. On the L2 halo it was
7.7 %, and the error fell from 18.5 to 3.1 km and stopped growing
(2.9 km in the last revolution). The certified ceiling carries over with the factor.

This bounds the fuel, not the position error. A proof that the error stays bounded is missing; the
part across is limited by the size of the corrections, which are random.

## Path or timetable

- *Timetable*: the error is measured against the place at the same time. All tables use this.
- *Path*: the error along the orbit is ignored. The column "across the orbit" shows it. The flights
  in the full equations reset the clock once per revolution from the estimate alone; only the
  target moves, while the ship and the physical time stay as they are.

The part along the orbit is 40 to 56 % of the mean square on the halo orbits.

## Limits of the deviation

With a limit of the RMS the lower bound of the growing mode stays valid. For the growing mode alone
and constant coefficients `accurate_correction_rate` gives the front. For all six coordinates there
is no floor that depends on the limit. That gap is the main open point: at 1 km the best rule found
needs 1.5 times the floor, and nothing says how much of this is needed.

Probabilities of escape: no ship was lost on the halo orbits in 40 flights each, which only shows
that the probability is below 7 % at 95 % confidence.
