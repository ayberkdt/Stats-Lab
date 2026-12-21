# Periodic control with a smallest impulse, a fixed cost and given times

Program `benchmarks/station_keeping_periodic_impulses.py`, record
`benchmarks/results/station_keeping_periodic_impulses.json`. One growing coordinate, linear motion,
restricted three-body problem, fixes every hour with 1 km and 1 cm/s per axis, random acceleration
1e-7 m/s². The engine is exact here; its errors are in
[FAIR_BASELINE_COMPARISON.md](FAIR_BASELINE_COMPARISON.md). The floors below are not shown for an engine with errors: Theorem 5 needs a
convex `F`, and with a smallest impulse `F` is not convex.

## The equation

Between fixes `m_k = p_k · x` is constant, `p` being the left solution of the growing mode. A fix adds
an independent normal `e_k` with variance `v_k`. An impulse of size `w` at fix `k` moves `m` by any `d` with
`|d| <= c_k w`, where `c_k` is the largest effect of a unit impulse: the engine can point anywhere. At the end of a revolution
`m` is multiplied by `λ`. The smallest impulse `a` limits the size of the vector, so a move `d` costs at least
`max(a, |d| / c_k)`; a small move is made by a tilted impulse of size `a`. With a fixed cost `K` and a set `S` of fixes with a chance,

    F_k(m) = min( G_k(m),  M_k(m) )   for k in S,      F_k(m) = G_k(m) otherwise,
    G_k(m) = E F_(k+1)(m + e_k) - r_k,
    M_k(m) = min over d != 0 of  max(a, |d| / c_k) + K + G_k(m + d),          F_(k+n)(λ m) = F_k(m).

`M` is the intervention operator and the first line is the periodic quasi-variational inequality in
discrete time: `F <= G`, `F <= M`, and one of both is an equality. The least cost per revolution is the sum of
`r_k`. An upper limit of the impulse is the same equation with `a <= |u| <= b`; it was not computed.

**What is solved and what is proved.** Value iteration on a grid gives `F` and a rule. This part proves
nothing. Then the inequalities are checked on the *whole line*, not at the grid points only:
`E F_(k+1)(m + e_k) >= G_k(m) + r_k`, `F_k <= G_k`, and `F_k(m) - G_k(m + d) <= max(a, |d| / c_k) + K` for all `d`. `F` and `G` are
linear between their places, so the mean is a closed form in the normal law. Violations are taken off
the result. By `floor_with_cost` (Lean, `StationKeepingFixes.lean`) every rule that sees only the past
then costs at least the sum. The arithmetic is double precision, **not ball arithmetic**, and the coefficients of the orbit
are the integrated ones. So the floors below are floors up to rounding, and only the case
without limits on the L2 halo has the full proof of
[VERIFIED_ORBIT_CERTIFICATION.md](VERIFIED_ORBIT_CERTIFICATION.md).

A floor for a small `a` also holds for any larger `a`, because fewer rules are allowed. The tables use the best one.

The upper number is flown: 3000 ships, 30 revolutions, new random numbers, one standard error. Where it lies below the bound, by at most one standard error, this is chance.

## The two limits

With constant coefficients the recursion must return the closed forms of ADR-0611 as the step
goes to zero (growth rate and noise one):

| Smallest | Fixed | Step | Recursion | Closed form |
| --- | --- | --- | --- | --- |
| 0 | 0 | 0.04 | 0.9342 | 0.9241 |
| 0 | 0 | 0.02 | 0.9297 | 0.9241 |
| 0 | 0 | 0.01 | 0.9282 | 0.9241 |
| 0.5 | 0 | 0.04 | 0.9526 | 0.9433 |
| 0.5 | 0 | 0.02 | 0.9487 | 0.9433 |
| 0.5 | 0 | 0.01 | 0.9472 | 0.9433 |
| 1.5 | 0 | 0.04 | 1.0968 | 1.0873 |
| 1.5 | 0 | 0.02 | 1.0926 | 1.0873 |
| 1.5 | 0 | 0.01 | 1.0912 | 1.0873 |
| 0 | 0.3 | 0.04 | 1.2930 | 1.2890 |
| 0 | 0.3 | 0.02 | 1.2915 | 1.2890 |
| 0 | 0.3 | 0.01 | 1.2914 | 1.2890 |
| 0.5 | 0.3 | 0.04 | 1.2930 | 1.2890 |
| 0.5 | 0.3 | 0.02 | 1.2915 | 1.2890 |
| 0.5 | 0.3 | 0.01 | 1.2914 | 1.2890 |

The difference at step 0.01 is below 0.5 % and falls with the step. For `a -> 0` and `K -> 0` on the L2 halo with hourly
chances the recursion gives 0.7473, inside the enclosure of ADR-0609 as sharpened by Gate B,
0.7469 to 0.7493. `a = 0.1 mm/s` and `a = 0` agree to four digits.

## The smallest impulse, one chance per day

| Orbit | Smallest, mm/s | Lower bound | Flown | Gap | Corrections per year | Trigger, mm/s | Remainder after the correction, mm/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Earth-Moon L2 halo | 0 | 0.855 | 0.857 ± 0.001 | 0.3 % | 248 | 2.3 to 2.5 | 2.2 to 2.4 |
| Earth-Moon L2 halo | 0.1 | 0.855 | 0.857 ± 0.001 | 0.3 % | 248 | 2.3 to 2.6 | 2.2 to 2.4 |
| Earth-Moon L2 halo | 0.3 | 0.855 | 0.857 ± 0.001 | 0.3 % | 243 | 2.4 to 2.6 | 2.1 to 2.3 |
| Earth-Moon L2 halo | 1 | 0.855 | 0.858 ± 0.001 | 0.3 % | 226 | 2.8 to 3.0 | 1.8 to 2.0 |
| Earth-Moon L2 halo | 3 | 0.870 | 0.873 ± 0.001 | 0.3 % | 178 | 3.9 to 4.2 | 0.9 to 1.2 |
| Earth-Moon L2 halo | 10 | 1.100 | 1.100 ± 0.001 | 0.1 % | 98 | 8.1 to 8.6 | 0.0 to 0.0 |
| Earth-Moon L2 halo | 30 | 1.945 | 1.955 ± 0.002 | 0.6 % | 63 | 21.0 to 22.9 | 0.0 to 0.0 |
| Earth-Moon L1 halo | 0 | 1.328 | 1.327 ± 0.002 | -0.1 % | 278 | 2.2 to 2.4 | 2.1 to 2.3 |
| Earth-Moon L1 halo | 0.1 | 1.328 | 1.327 ± 0.002 | -0.1 % | 277 | 2.2 to 2.4 | 2.1 to 2.3 |
| Earth-Moon L1 halo | 0.3 | 1.328 | 1.327 ± 0.002 | -0.1 % | 273 | 2.3 to 2.5 | 2.0 to 2.2 |
| Earth-Moon L1 halo | 1 | 1.329 | 1.328 ± 0.002 | -0.1 % | 259 | 2.7 to 2.8 | 1.7 to 1.8 |
| Earth-Moon L1 halo | 3 | 1.343 | 1.342 ± 0.002 | -0.0 % | 220 | 3.7 to 3.9 | 0.7 to 0.9 |
| Earth-Moon L1 halo | 10 | 1.625 | 1.626 ± 0.002 | 0.1 % | 137 | 7.8 to 8.1 | 0.0 to 0.0 |
| Earth-Moon L1 halo | 30 | 2.782 | 2.786 ± 0.003 | 0.1 % | 88 | 19.3 to 20.6 | 0.0 to 0.0 |
| Earth-Moon L2, near the Moon | 0 | 0.252 | 0.254 ± 0.001 | 0.7 % | 140 | 3.0 to 5.4 | 2.9 to 5.3 |
| Earth-Moon L2, near the Moon | 0.1 | 0.252 | 0.254 ± 0.001 | 0.7 % | 140 | 3.0 to 5.4 | 2.9 to 5.3 |
| Earth-Moon L2, near the Moon | 0.3 | 0.252 | 0.254 ± 0.001 | 0.8 % | 134 | 3.2 to 5.5 | 2.9 to 5.2 |
| Earth-Moon L2, near the Moon | 1 | 0.252 | 0.254 ± 0.001 | 0.7 % | 114 | 3.5 to 5.8 | 2.5 to 4.8 |
| Earth-Moon L2, near the Moon | 3 | 0.256 | 0.258 ± 0.001 | 0.9 % | 71 | 4.5 to 8.0 | 1.5 to 5.0 |
| Earth-Moon L2, near the Moon | 10 | 0.306 | 0.306 ± 0.001 | 0.0 % | 29 | 8.9 to 21.7 | 0.0 to 2.8 |
| Earth-Moon L2, near the Moon | 30 | 0.504 | 0.521 ± 0.002 | 3.4 % | 17 | 22.9 to 44.4 | 0.0 to 1.6 |

Fuel in m/s per year. Trigger and remainder are the needed correction in mm/s before and after; the range is over the chances of a revolution.
A remainder of zero means that the whole deviation is removed.

- **Up to 1 mm/s the smallest impulse costs less than 0.1 %. At 3 mm/s it costs 1 to 2 %, at 10 mm/s 20 to 28 %, and
  at 30 mm/s it more than doubles the fuel.** The scale is the noise: one day adds a few mm/s to the needed correction.
- **Two kinds of correction.** Up to 3 mm/s the rule waits until the needed correction exceeds the smallest impulse by 1 to 2.5 mm/s
  and then removes just the smallest impulse along the mode; the rest stays. From 10 mm/s on it waits for less than the smallest impulse,
  on the L2 halo 8.1 to 8.6 mm/s, and removes the whole deviation with one tilted impulse of 10 mm/s. With a limit on the part along
  the mode instead, the rule went past zero (the second error below).
- **Hysteresis.** Nothing happens between the target and the trigger.
- **The trigger varies along the orbit** by a few per cent on the halo orbits and by a factor of 1.7 to 2.4 close to
  the Moon, depending on the smallest impulse. A single constant trigger is adequate on the former and wrong on the latter.

## How often a chance comes

| Orbit | Smallest, mm/s | Hours between chances | Lower bound | Flown | Gap | Corrections per year |
| --- | --- | --- | --- | --- | --- | --- |
| Earth-Moon L2 halo | 0.3 | 1.0 | 0.746 | 0.748 ± 0.001 | 0.2 % | 1207 |
| Earth-Moon L2 halo | 0.3 | 23.7 | 0.855 | 0.857 ± 0.001 | 0.3 % | 243 |
| Earth-Moon L2 halo | 0.3 | 50.8 | 1.035 | 1.037 ± 0.001 | 0.2 % | 149 |
| Earth-Moon L2 halo | 0.3 | 88.9 | 1.459 | 1.461 ± 0.002 | 0.2 % | 95 |
| Earth-Moon L2 halo | 10 | 1.0 | 0.997 | 0.999 ± 0.001 | 0.3 % | 100 |
| Earth-Moon L2 halo | 10 | 23.7 | 1.100 | 1.100 ± 0.001 | 0.1 % | 98 |
| Earth-Moon L2 halo | 10 | 50.8 | 1.238 | 1.239 ± 0.001 | 0.1 % | 96 |
| Earth-Moon L2 halo | 10 | 88.9 | 1.568 | 1.568 ± 0.002 | 0.0 % | 83 |
| Earth-Moon L1 halo | 0.3 | 1.0 | 1.099 | 1.101 ± 0.001 | 0.1 % | 1474 |
| Earth-Moon L1 halo | 0.3 | 23.9 | 1.328 | 1.327 ± 0.002 | -0.1 % | 273 |
| Earth-Moon L1 halo | 0.3 | 47.7 | 1.695 | 1.695 ± 0.002 | -0.1 % | 169 |
| Earth-Moon L1 halo | 0.3 | 95.4 | 3.365 | 3.365 ± 0.006 | 0.0 % | 91 |
| Earth-Moon L1 halo | 10 | 1.0 | 1.419 | 1.422 ± 0.002 | 0.2 % | 142 |
| Earth-Moon L1 halo | 10 | 23.9 | 1.625 | 1.626 ± 0.002 | 0.1 % | 137 |
| Earth-Moon L1 halo | 10 | 47.7 | 1.903 | 1.901 ± 0.002 | -0.1 % | 127 |
| Earth-Moon L1 halo | 10 | 95.4 | 3.422 | 3.418 ± 0.006 | -0.1 % | 88 |
| Earth-Moon L2, near the Moon | 0.3 | 1.0 | 0.124 | 0.125 ± 0.000 | 0.6 % | 69 |
| Earth-Moon L2, near the Moon | 0.3 | 22.5 | 0.252 | 0.254 ± 0.001 | 0.8 % | 134 |
| Earth-Moon L2, near the Moon | 0.3 | 52.5 | 0.268 | 0.270 ± 0.001 | 0.9 % | 87 |
| Earth-Moon L2, near the Moon | 0.3 | 78.7 | 0.126 | 0.127 ± 0.000 | 0.6 % | 44 |
| Earth-Moon L2, near the Moon | 10 | 1.0 | 0.204 | 0.207 ± 0.001 | 1.3 % | 19 |
| Earth-Moon L2, near the Moon | 10 | 22.5 | 0.306 | 0.306 ± 0.001 | 0.0 % | 29 |
| Earth-Moon L2, near the Moon | 10 | 52.5 | 0.321 | 0.322 ± 0.001 | 0.4 % | 30 |
| Earth-Moon L2, near the Moon | 10 | 78.7 | 0.207 | 0.209 ± 0.001 | 1.1 % | 19 |

- On the halo orbits the cost grows with the waiting time, faster than linearly. Three chances per
  revolution on the L1 halo cost three times as much as hourly ones.
- With rare chances the smallest impulse matters less: at 95 h on the L1 halo 10 mm/s costs 2 % more than 0.3 mm/s, at one hour 29 % more.
- Near the Moon the *place* decides. Two chances per revolution, one of them at the best place, are as good as hourly
  chances (0.127); seven per revolution that miss the place cost twice as much.

## A fixed cost per correction

| Orbit | Fixed cost, mm/s | Lower bound | Total flown | Gap | Corrections per year |
| --- | --- | --- | --- | --- | --- |
| Earth-Moon L2 halo | 0.3 | 0.917 | 0.920 ± 0.001 | 0.3 % | 190 |
| Earth-Moon L2 halo | 3 | 1.301 | 1.305 ± 0.002 | 0.3 % | 121 |
| Earth-Moon L1 halo | 0.3 | 1.402 | 1.401 ± 0.002 | -0.1 % | 232 |
| Earth-Moon L1 halo | 3 | 1.907 | 1.909 ± 0.002 | 0.1 % | 163 |

## Refinement

For the L2 halo at 10 mm/s the bound rises from 1.077 to 1.099 and 1.100 with 80, 320 and 480 cells, and the
recursion falls from 1.105 to 1.101 and 1.101. A large impulse makes kinks of `F`, so all settings with 10 and 30 mm/s
use 480 cells and the others 160.

**An error of the first version.** It compared `F_k` before a correction with `F_k` after it. That allows a second correction at the same time, which the rules do not
have. The bound stayed true but was weak where a second correction would help: 2.10 against the flown 3.53 on the L1 halo with chances every 95 h and 10 mm/s; now it is 3.54, and the flown 3.532 ± 0.006 lies within the noise of it. The second
reader found the reason (INDEPENDENT_REPRODUCIBILITY_AUDIT.md). Now the value before a correction is compared with the value `G_k`
after it, and `floor_with_cost` in Lean has the two functions apart.

**A second error, found by the same reader.** The first version limited the part of the impulse along the growing mode. The engine of the
comparison, and of a spacecraft, limits the size of the vector, and a tilted impulse of the smallest size makes any smaller move. So the
earlier floors for 10 and 30 mm/s were no floors: on the L2 halo with daily chances 1.104 and 2.046, where the reader's own recursion with
tilted impulses gave 1.1006 and 1.956. Now the recursion and the check allow tilted impulses. The floors fell by up to 7 % at 10 and 30 mm/s
and did not change up to 3 mm/s. The test `test_a_tilted_impulse_is_never_dearer` shows on a constant problem that the old floor lies above the new cost.

## Which sizes are real

These are published values. They are parameters of particular missions and are not mixed with the study.

| Mission | Value | Source |
| --- | --- | --- |
| JWST | Station keeping every 21 days; burns shorter than 10 s are skipped; burns of 3.2 to 10.5 cm/s in the first months | AAS 22-611, NTRS 20220010259 |
| JWST, planning | Error of execution 0.2 cm/s; corrections below 12 cm/s skipped | Dichmann et al., 24th ISSFD 2014 |
| Near-rectilinear orbit | Fixed error of 8 cm/s, proportional error 7000 ppm, angle 0.1° (three standard deviations) | AAS 23-364, NTRS 20220019162 |
| CAPSTONE | Smallest maintenance manoeuvre near 9.5 cm/s; 21 manoeuvres in over 500 days | NTRS 20240004138 |

No source for the smallest impulse of a particular hydrazine engine on such a mission was found, so none is quoted.
All these manoeuvres are cm/s, ten times the range of the study. They belong to much rarer chances
and to larger navigation or model errors. With errors `s` times as large and the smallest impulse `s` times as
large, and the random acceleration `s` times as large, the linear problem gives `s` times the fuel. So the table for 10 mm/s and 1 km, 1 cm/s
also describes 10 cm/s with 10 km and 10 cm/s, at ten times the fuel.

## Status

**Gate D: partially passed.** The periodic impulse problem has bounds from both sides. With one chance per day the gap is
below 1 % in 20 of 21 settings and 3.4 % in the other, near the Moon with 30 mm/s. With other spacings it is at most
1.3 %. The constant and the unlimited cases are recovered. The gate stays partial because the bounds with limits are checked in
double precision and not by ball arithmetic. Not done: an upper limit of the impulse, and a floor for a smallest
impulse together with a limit on the accuracy.
