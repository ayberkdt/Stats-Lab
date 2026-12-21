# The Earth-Moon L2 family down to the near-rectilinear orbits

Program `benchmarks/station_keeping_family.py`, record `benchmarks/results/station_keeping_family.json`
(36 orbits), circular restricted three-body problem, fixes every hour with 1 km and 1 cm/s per axis,
random acceleration 1e-7 m/s². Ordinary floating point, no enclosure. Every third orbit:

| Period, days | Closest to the Moon, km | Largest multiplier | Doubling time, days | Effect, largest over least | Distance at the best place, km | cos with the velocity there | Innovation per revolution, mm/s | **Floor of the growing mode**, m/s per year | **LQ rule, 1 km RMS**, hourly | LQ rule, 1 km, daily | LQ rule, 3 km, daily |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 14.82 | 50,811 | 1194 | 1.5 | 1.3 | 54,562 | 0.52 | 3.2 | 0.747 | 1.160 | 1.227 | 0.990 |
| 14.75 | 49,412 | 1018 | 1.5 | 1.3 | 52,892 | 0.57 | 3.2 | 0.732 | 1.154 | 1.221 | 0.973 |
| 14.62 | 47,285 | 780.6 | 1.5 | 1.4 | 50,244 | 0.65 | 3.2 | 0.707 | 1.145 | 1.210 | 0.946 |
| 14.39 | 44,117 | 504.3 | 1.6 | 1.5 | 46,273 | 0.75 | 3.2 | 0.668 | 1.131 | 1.202 | 0.909 |
| 14.07 | 40,517 | 293.7 | 1.7 | 1.6 | 42,105 | 0.83 | 3.2 | 0.621 | 1.116 | 1.184 | 0.861 |
| 13.48 | 35,160 | 124.4 | 1.9 | 2.0 | 36,462 | 0.90 | 3.3 | 0.552 | 1.104 | 1.179 | 0.805 |
| 12.51 | 28,500 | 39.71 | 2.4 | 2.7 | 29,409 | 0.96 | 3.7 | 0.465 | 1.114 | 1.196 | 0.754 |
| 10.84 | 19,641 | 5.125 | 4.6 | 3.8 | 19,886 | 0.99 | 3.6 | 0.239 | 1.164 | 1.254 | 0.717 |
| 9.28 | 12,829 | -1.659 | 12.7 | 2.7 | 75,948 | 0.93 | 4.1 | 0.133 | 1.198 | 1.314 | 0.697 |
| 8.16 | 8,495 | -3.025 | 5.1 | 2.8 | 8,863 | 0.99 | 3.3 | 0.194 | 1.192 | 1.328 | 0.663 |
| 7.15 | 4,977 | -2.758 | 4.9 | 2.9 | 5,258 | 1.00 | 2.6 | 0.162 | 1.155 | 1.246 | 0.642 |
| 6.38 | 2,784 | -1.956 | 6.6 | 2.8 | 3,586 | 1.00 | 2.2 | 0.111 | 1.108 | 1.262 | 0.558 |
| 5.86 | 1,617 | 1 | – | 22.1 | 3,236 | 1.00 | – | – | 1.066 | 1.173 | 0.489 |

The last three columns use all six coordinates and no smallest impulse. They are achievable costs
of one kind of rule. Near-rectilinear in the usual sense are the orbits with a closest approach below
about 17,000 km. Distances are from the centre of the Moon, whose radius is 1737 km; the last orbit runs
through the Moon and only marks the end of the family.

## The answer to the question of weak instability

**The floor of the growing mode falls by a factor of nine along the family, from 0.75 to 0.08 m/s per
year. The fuel for a position error of 1 km does not fall: it stays between 1.07 and 1.20.** At 1 km the
instability hardly matters. The fuel goes into the repair of what the navigation errors do to all
six coordinates, and these errors are the same on every orbit.

The factors of the floor, in this order:

1. *Growth.* The doubling time rises from 1.5 to about 5 days. This alone would lower the cost.
2. *Noise.* The innovation of the growing coordinate per revolution, measured at the best
   place, stays between 2 and 4 mm/s. It does not fall with the growth.
3. *Revolutions.* The period falls from 14.8 to 6 days, so there are more than twice as many
   innovations per year.
4. *Accuracy.* The floor allows any drift in the other five coordinates. The linear quadratic rule at
   1 km needs 0.4 m/s per year more than this floor on the halo orbit and about 1 m/s per year more on the
   near-rectilinear ones. That is not the price of accuracy: on the halo orbit the floor for 1 km is 0.87 and a trained rule
   reaches 0.97 (FULL_STATE_FUEL_ACCURACY_FRONTIER.md), so the price is 0.1 to 0.2 m/s per year there. For the
   near-rectilinear orbits there is no floor with accuracy, and that the fuel does not fall is shown for the linear quadratic rule only.

So a small multiplier is no sign of cheap station keeping. It is a sign that the scalar theorem
says little about the mission.

## Where the scalar theorem applies

- **One growing mode** (multiplier above one, or below minus one): the floor applies. With a negative
  multiplier the coordinate changes its sign each revolution; `F_k` is even, so the proof is unchanged.
- **No growing mode**: at 10.28, 9.76 and 5.86 days. All multipliers have size one up to the
  accuracy of the integration. The floor is zero and the table has no entry. Fuel at 1 km is
  as high as elsewhere.
- **Two growing modes**: at 11.99 days a second multiplier of -1.009. The scalar floor of the stronger mode would
  still be a bound; the table leaves it out, because Theorem 9 would be needed for a good one.

A "–" in the last three columns means that the largest weight of the sweep still gives a smaller error.

## Direction and place

- Close to the Moon the best correction lies along the velocity: the cosine rises from 0.52 to 1.00.
  A correction along the velocity changes the energy most, and energy decides the period.
- Its place is near the closest approach for most of the family (compare the second and sixth
  columns). In the full equations this is the dangerous place: ADR-0609 lost 13 of 40 ships with
  such corrections, since a change of energy moves the ship along the orbit. The linear floor stays a
  floor, but a rule that uses this place is no advice for a mission.
- The effect at the best place is up to 3.8 times the smallest one, against 1.3 on the halo
  orbit. **Few well-placed chances therefore beat many evenly spaced ones.** On the orbit of 6.56 days two
  chances per revolution, one of them at the best place, need 0.127 m/s per year for the growing mode; one chance
  every 22.5 h, none of them there, needs 0.254 (PERIODIC_IMPULSE_CONTROL.md).

## Limits

Restricted problem and linear motion. The neighbourhood of a near-rectilinear orbit in which linear
motion is a good model is small, and the numbers for 3 km and more are optimistic there. The 9:2 orbit of the
Gateway was not studied in an ephemeris model.
