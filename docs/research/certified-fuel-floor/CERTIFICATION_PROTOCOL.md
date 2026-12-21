# Certification protocol

## What is certified

`L <= J* <= U` for the problem of PERIODIC_CONTROL_PROOFS.md with coefficients that lie, in each
part, within given intervals. `Gap = (U - L) / L`. Both numbers belong to the same assumptions:
no constraint on the deviation, corrections of any size at any time. With intervals the floor holds for
every orbit in them; the ceiling says that each of these orbits has a rule as good, which knows the true
coefficients.

## Steps

1. *Enclosure.* `enclose_scaled_orbit` computes `h`, the clock, the prices `√(2h) / G` and, for
   intervals, the range of the drift and of the noise relative to the middle values. All
   operations round outwards.
2. *Proposal.* `benchmarks/station_keeping_certificates.py` solves a linear programme for `L`
   and one for `U`, on 40 to 44 cells in time and 24 or 25 pieces in the deviation. The band
   comes from an approximate obstacle problem. Nothing here has to be right.
3. *Check.* `certified_fuel_floor` and `certified_fuel_ceiling` take the proposal as exact
   rational numbers. The gain is a polynomial on each cell; its Bernstein coefficients bound it
   on the whole cell. The price is checked on each fine cell of the orbit, by the coefficients
   of the slope restricted to that cell. Beyond the last knot the gain is linear and must not
   fall. No rounding occurs before the last conversion, which rounds to the safe side.
4. *Report.* A failed check raises an error. It never returns a weaker number silently.

## Sources of error

| Source | Covered? |
| --- | --- |
| Residual between grid points | Yes, by Bernstein coefficients |
| Infinite range of the deviation | Yes, by the linear continuation |
| Solver tolerance of the programme | Yes, the solution is checked, not trusted |
| Rounding | Yes in the check (rational numbers); in the enclosure outward, if exp and log of the platform are right within four units in the last place |
| Coefficients that vary within a part | Yes, if the intervals contain them. The ripple cases do this for a smooth function |
| Integration of the orbit, monodromy matrix, Floquet vector, filter variance | **No.** The orbit cases use point values from a numerical integration |
| Truth of the model: one mode, white noise, linear | No; a statement about the model |

The orbit numbers are therefore certified for the listed coefficients, and not for the true
orbit. An interval integration of the variational equations would close this step. With all
coefficients uncertain by 0.01 % and 0.1 % the gap of the energy-neutral case of the Earth-Moon
L2 halo grows from 4.1 to 4.1 and 4.8 %, so the method can absorb such intervals.

## Results

Reference problem, response `1 + cos(2πτ/P) / 2`, valid for the smooth function (scaled units):

| Period | Quick bounds | L | Obstacle problem | U | Gap |
| --- | --- | --- | --- | --- | --- |
| 0.25 | 0.616 - 0.679 | 0.651 | 0.653 | 0.655 | 0.6 % |
| 0.5 | 0.616 - 0.733 | 0.685 | 0.689 | 0.691 | 0.8 % |
| 1 | 0.629 - 0.829 | 0.750 | 0.755 | 0.759 | 1.3 % |
| 2 | 0.726 - 0.975 | 0.870 | 0.879 | 0.889 | 2.2 % |
| 6 | 0.936 - 1.067 | 1.034 | 1.047 | 1.058 | 2.4 % |
| 12 | 1.000 - 1.067 | 1.050 | 1.067 | 1.080 | 2.9 % |

Orbits, sensor of 1 km and 1 cm/s once per hour, 1e-7 m/s² random acceleration, m/s per year:

| Orbit | Corrections | Quick bounds | L | U | Gap |
| --- | --- | --- | --- | --- | --- |
| Earth-Moon L2, near the Moon | free | 0.094 - 0.138 | 0.117 | 0.120 | 2.4 % |
| Earth-Moon L2, near the Moon | neutral | 0.257 - 0.296 | 0.283 | 0.286 | 0.8 % |
| Earth-Moon L2 halo | free | 0.748 - 0.751 | 0.749 | 0.753 | 0.5 % |
| Earth-Moon L2 halo | neutral | 0.900 - 1.044 | 0.982 | 1.022 | 4.1 % |
| Earth-Moon L1 halo | free | 1.104 - 1.108 | 1.106 | 1.113 | 0.6 % |
| Earth-Moon L1 halo | neutral | 1.227 - 1.306 | 1.285 | 1.312 | 2.1 % |
| Earth-Moon L1, in the plane | free | 1.121 - 1.126 | 1.123 | 1.130 | 0.6 % |
| Earth-Moon L1, in the plane | neutral | 1.273 - 1.433 | 1.360 | 1.412 | 3.9 % |
| Sun-Earth L2 halo | free | 0.121 - 0.122 | 0.122 | 0.123 | 0.9 % |
| Sun-Earth L2 halo | neutral | 0.137 - 0.145 | 0.144 | 0.146 | 1.8 % |
| Sun-Earth L1 halo | free | 0.125 - 0.126 | 0.126 | 0.127 | 0.8 % |
| Sun-Earth L1 halo | neutral | 0.145 - 0.164 | 0.156 | 0.162 | 3.6 % |

"Free" means corrections in the best direction, "neutral" those that do not change the energy.
For the free corrections of the halo orbits the quick bounds are as close as the certified ones.

## Finite missions

`finite_time_fuel_floor`: `L` times the duration less the price of the deviation left at the end.
For the Earth-Moon L2 halo one growth time costs about 4 mm/s, so for a mission of a year the end
term is below 1 % of the floor if the final deviation is within the band.
