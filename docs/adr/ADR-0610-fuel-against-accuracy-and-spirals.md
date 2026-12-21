# ADR-0610: Fuel against accuracy, and growing oscillations

- Status: Accepted
- Date: 2026-12-21

## Context

ADR-0608 left open the least fuel for a given accuracy and the least fuel for a deviation
that turns while it grows. Both have closed answers.

## Decision

`uncertis.engineering.aerospace.station_keeping_bounds` adds two functions.

- `accurate_correction_rate` returns the least mean velocity change among all rules whose
  estimated deviation has at most a given root mean square, and its band
  ([EQ-AERO-SKBOUND-002]).
- `spiral_correction_rate` returns the least mean velocity change for a growing oscillation
  and the radius of the disc that attains it ([EQ-AERO-SKBOUND-003]).

## Argument

Scaled units, `D` the Dawson function, `b` the edge of least fuel.

*Accuracy.* Reflection at `a <= b` costs `r = 1 / (2 D(a))` and has the mean square
`a r - 1/2`. Choose `A >= 0` with `(1 + A a) D'(a) = A D(a)`. The function with the slope
`K D(x) - A x`, `K = (1 + A a) / D(a)`, inside the band and one outside has a gain that,
with `A x^2` added, is at least `r + A (a r - 1/2)` everywhere, and its slope is at most one.
So fuel plus `A` times the mean square is least for this band, and no rule with the same or a
smaller mean square needs less fuel (Lean: `cost_slope`, `slope_mem`, `outside`, `front`).

*Spiral.* For a function of the distance alone the turn drops out. The slope
`p (1 - exp(-r^2)) / r` has the constant gain `p`; it stays at or below one and touches one at
`R` for `p = R + 1 / (2 R)` and `exp(R^2) = 1 + 2 R^2` (Lean: `radial_generator`,
`slope_le`, `slope_edge`, `outside_ge`, `exists_root`).

The step from the random process to these inequalities is the one of ADR-0608 and not in
Lean.

## Status of the result

The first result is close to known theory: singular control with a running cost and
reflection at two barriers [REF-ALVAREZ-2018]. The drift `x` with the running cost `A x^2`
does not meet all the assumptions there, and the closed form was not found. For the
second, a paper on reflection of Brownian motion without drift finds a ball
(arXiv 2311.06639, seen as a search result only). Potentially novel; literature
verification is incomplete.

## Evidence

- Simulations of the scaled process agree with the law within 0.8 % for three accuracies
  and two rates of turn.
- A dynamic programme over all rules in the plane, run outside the repository on a coarse
  grid, gives 1.58 to 1.59 for the spiral against 1.567, without and with a turn.

## Consequences

- Halving the allowed deviation doubles the fuel once it is well below
  `0.6 s / sqrt(l)`; above this value accuracy is free.
- The accuracy is that of the growing part. The oscillations about the point come on top.

## Not decided here

- Spirals for which the effect depends on the direction. At a triangular point with the mass
  ratio of Pluto and Charon the smallest effect is 0.51 of the largest; the disc is then not
  the best region, and the value with the largest effect is a lower bound only. A search over
  ellipses found 2.17 against this bound of 1.57 and 2.33 for the disc.
- The fuel for a given distance of the ship, which includes the other modes.
