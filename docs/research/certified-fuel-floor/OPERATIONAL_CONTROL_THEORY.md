# Operational limits

![Cost of operational limits](figures/operational_limits.png)

*(a) Fuel with a smallest impulse, relative to the least fuel, for constant coefficients of the same
mean price. (b) Fuel if corrections are possible at regular times only.*

The unit of velocity change is `u = s / (√l c)`, the unit of time the growth time `1 / l`. Every law
below depends on the ratios to these units only.

## Smallest impulse

Rule: wait until the deviation reaches `a + m`, correct by exactly `m` to `a`, where the Dawson
function is equal at both ends. Best among all rules (Theorem 6). Relative cost `1 + (m/u)²/12` for
small `m`; 1.02 at `u/2`, 1.08 at `u`, 1.30 at `2u`.

Along the orbits, as an estimate with constant coefficients. Relative fuel, corrections per year in
brackets:

| Orbit | Growth time, days | u, mm/s | 1 mm/s | 3 mm/s | 10 mm/s | 30 mm/s |
| --- | --- | --- | --- | --- | --- | --- |
| Earth-Moon L2, near the Moon | 8.4 | 5.8 | 1.00 (232) | 1.02 (79) | 1.23 (29) | 2.14 (17) |
| Earth-Moon L2 halo | 2.1 | 4.6 | 1.00 (753) | 1.03 (259) | 1.33 (100) | 2.45 (61) |
| Earth-Moon L1 halo | 1.6 | 5.1 | 1.00 (1111) | 1.03 (380) | 1.29 (143) | 2.32 (85) |
| Earth-Moon L1, in the plane | 1.5 | 5.1 | 1.00 (1129) | 1.03 (386) | 1.28 (145) | 2.31 (87) |
| Sun-Earth L2 halo | 25.3 | 9.2 | 1.00 (122) | 1.01 (41) | 1.10 (13) | 1.63 (7) |
| Sun-Earth L1 halo | 23.8 | 8.9 | 1.00 (126) | 1.01 (42) | 1.10 (14) | 1.66 (7) |

The rule of ADR-0609 with a thousand corrections a year is thus not needed: with impulses of 3 mm/s
a quarter of them suffices for 3 % more fuel. The estimate uses the mean price and not the best
place on the orbit; near the Moon, where the response changes most, it is too high.

## Fixed cost

`J = mean velocity change + κ × number of corrections`. Trigger `B`, target `a` with `D(a) = D(B)` and
`J = 1 / (2 D(a))` (Theorem 7; quasi-variational inequality checked by its two inequalities).
As `κ -> 0` the cost tends to the floor like `(3κ/4)^(2/3)`, so even a small fixed cost is felt: 4 %
at `κ = 0.01 u`.

## Corrections at regular times

The deviation between two chances is Gaussian with known mean and variance. The table gives the best
rule that cuts the deviation to a band. That this form is best among all rules was not proved.

| Growth times between chances | Band | Cut to the band | To zero |
| --- | --- | --- | --- |
| 0.02 | 0.84 | 1.005 | 6.167 |
| 0.05 | 0.79 | 1.013 | 3.960 |
| 0.1 | 0.74 | 1.027 | 2.873 |
| 0.2 | 0.66 | 1.057 | 2.141 |
| 0.4 | 0.55 | 1.124 | 1.690 |
| 0.6 | 0.46 | 1.199 | 1.550 |
| 0.8 | 0.38 | 1.285 | 1.517 |
| 1 | 0.32 | 1.383 | 1.543 |
| 1.5 | 0.20 | 1.709 | 1.778 |
| 2 | 0.12 | 2.203 | 2.235 |
| 3 | 0.04 | 4.074 | 4.082 |

One chance per tenth of the growth time costs 3 %, one per growth time 38 %. From two growth times
on, correcting to zero is as good. For periodic coefficients the Bellman equation was not solved.

## Errors of execution

- Unbiased errors: the floor for the commanded fuel stays valid for rules with finitely many corrections
  in a finite time (Theorem 5).
- Bias `β` of the gain: divide by `1 + β`.
- In flights with 3 % random error of size and direction the fuel changed by less than the
  statistical error.
- Not treated: a constant error of the direction, a fixed part of the error, delays, a largest thrust.

## Map in dimensionless numbers

A design is described by the smallest impulse `m / u`, the spacing of the chances `l d`, the fixed
cost `κ / u` and the change of the response over a growth time. The first three have the tables above,
one at a time; for combinations only `m` with `κ` is solved.
