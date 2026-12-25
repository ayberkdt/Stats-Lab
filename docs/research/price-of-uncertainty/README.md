# The price of uncertainty in station keeping

Research log of 22 December 2026; the literature was compared again and corrected later on the same day.
Labels: **derived** (argument written here, not reviewed by a person), **certified** (derived, and every inequality
that a computer had to test was tested in rational arithmetic, without rounding), **numerical**, **open**. Nothing
here is proved in Lean.

## The method in five lines

At each chance to correct, ask the usual targeter for its burn, then shorten it.

1. `M` is the burn that the targeter asks for, with the best estimate of the state.
2. `sigma_M` is the standard deviation of that number: the error of the orbit solution **and** all
   disturbances still to come, each carried to the burn. Without a covariance, take the root mean square
   `d` of the changes `M_now - lambda * (M_before + burn_before)`; then `sigma_M = d / sqrt(lambda^2 - 1)`.
   **Do not take the covariance at the burn alone.** On the near-Moon orbit it gives 0.12 cm/s, with the disturbances to come it is 0.51. A cut from the smaller number keeps less than half of the gain (fuel +10.5 % over the least instead of +0.05 %; burning all +18.8 %).
3. `lambda` is the growth of a deviation from one chance to the next, `x = ln(lambda)`.
4. Burn `|M| - t * sigma_M` in the direction asked for; if that is negative, do not burn.
   **`t = 1.307 - 0.824 sqrt(ln lambda)`**, which costs at most 0.07 % more than the best cut for `lambda` from 1.01 to 8. It is negative from `lambda = 12.4` on; take zero then, burn all.
   With that the excess is at most 0.51 % for every growth computed up to 50 (worst at 12.4, `benchmarks/station_keeping_trigger.py`).
5. Mean fuel per chance: `C * sigma_M`, `C = 1.3069 * x * exp(0.2586 x + 0.0673 x^2)` (within 0.35 % for
   `x` from 0.02 to 2).

| growth per chance | `C` | best cut (the formula gives up to 0.03 more) | chances used | burn to zero | best skip rule | best partial burn |
|---:|---:|---:|---:|---:|---:|---:|
| 1.11 | 0.134 | 1.05 | 35 % | +180 % | +30 % | +25 % |
| 1.49 | 0.587 | 0.78 | 63 % | +51 % | +22 % | +12 % |
| 2.19 (Gateway orbit, once a turn) | 1.307 | 0.55 | 81 % | +19 % | +14 % | +6 % |
| 2.46 | 1.567 | 0.49 | 85 % | +15 % | +11 % | +5 % |
| 3.32 | 2.349 | 0.37 | 91 % | +8 % | +7 % | +3 % |

The last three columns are extra fuel; skip and partial rules were tuned for each row on a coarse grid. A cut that
is wrong by 25 % costs about 1 % for a growth of 2 and at most 4 % at 1.1. For `N` chances a year
the 99 % budget is close to `N C sigma_M (1 + 2.33 s / sqrt(N))`, `s` near 1 for a growth of 2 (1.31 by
the formula against 1.33 simulated for 56 chances).

For a crossing targeter this is a *tolerance*: let the target velocity miss by `t` times its own forecast
standard deviation. That a tolerance can be too tight and too loose is **known** (AAS 17-395 says so in words and takes 0.45 m/s for the near-Moon
orbits). On the 9:2 orbit 1 cm/s of burn at apolune is worth 28 m/s of the target velocity 6.5 turns ahead (`station_keeping_literature_checks.py`; an earlier version said 24), so the best cut for a forecast error of
0.5 cm/s is a tolerance of about 7.7 m/s. Tolerances of this kind are in use: search summaries of Thompson, Bolliger, Re and Davis
(AIAA 2022-2275, full text **not read**) speak of 0.45, 2 and 5 m/s. What is offered here is the value.

As functions (`benchmarks/station_keeping_rule.py`), for the Gateway orbit with one chance a turn and a forecast error of 0.5 cm/s:

```
places(2.19)                       # 0.577: stop each burn 0.577 sigma before the target
burn([1.8, 0.2, -0.9], 0.5, 2.19)  # asked 1.8, 0.2, -0.9 cm/s; made 1.51, 0, -0.61
yearly_fuel(0.5, 2.19, 55.7)       # 36.4 cm/s a year
setting(0.35, 0.0194, 0.75)        # 8.0: turns N that leave at most about 0.35 h of phase error
```

### Where the numbers come from

No number in the rule is fitted; the one fit is in the fuel.

- **1.307** is `sqrt(2) y` with `y` the root of `2 y D(y) = 1`, `D` Dawson's integral: the distance, in units of `sigma_M`, at which the growth of the deviation costs least to hold.
- **0.824** is `-zeta(1/2) / sqrt(pi)`. Between two chances the ship passes the place of the burn unseen; the mean overshoot of a walk with normal steps is `0.5826` steps, `0.5826 = -zeta(1/2) / sqrt(2 pi)`, and a step is
  `sqrt(2 ln lambda) sigma_M` for a growth near one. The constant is **known** (Chernoff; Siegmund and Yuh; Broadie, Glasserman and Kou 1997 use it to correct barrier options that are watched at discrete times). The same shift of a *reflecting* edge in singular control is **known** too: Lai, Yao and AitSahlia (2007, Section 5, read) correct the edge of a monotone follower with it and trace the link between control and stopping to Bather and Chernoff (1967), "Sequential decisions in the control of a spaceship" [REF-BATHER-CHERNOFF-1967]. They treat a Brownian motion and a finite time. An earlier version of this log called the use here not found elsewhere; what was not found is the case of an unstable motion with a long-run mean cost, and the use for station keeping.
- **1/4**, the first correction of the fuel, `C = 1.307 x (1 + x/4 + ...)`, is exact. The numbers 0.2586 and 0.0673 are a fit that holds for larger `x`.
- With a dear side that costs `r` times as much the same formula holds with another first number: **burn down to `R - 0.824 sqrt(ln lambda)` on the cheap side and to `R/r - 0.824 sqrt(ln lambda)` on the dear one**, where `R` is the root of
  `g(R/sqrt 2) + g(R/(r sqrt 2)) = 0`, `g(y) = exp(y^2)/y - sqrt(pi) erfi(y)`.

Label: **derived** for a growth near one (see Why); that it stays good up to a growth of 8 is **numerical**: 54 cases with `r` from 1 to 10, worst excess 0.13 %. An earlier version of this log used `t = 1.134 lambda^-0.935`, a fit
for growths from 1.1 to 4.5 that is as good there; some scripts still use it or the exact best cut. `benchmarks/station_keeping_rule.py` has the rule as functions.

### Which line is needed when

`a` is the size of the asked burn, `s = sigma_M sqrt(lambda^2 - 1)`. Each line changes only what it names; the sections below give ranges, proofs and tests.

| situation | what to do |
|---|---|
| thrust in every direction | burn `a - t sigma_M` |
| no covariance at hand | take `sigma_M` from the changes of the asked burn |
| no burn may be smaller than `m` | burn if `a >= t sigma_M + 0.6 m`, then `max(a - t sigma_M, m)` |
| burns to one side cost `r` times as much, `lambda > 0` | burn down to `R - d` on the cheap side, to `R/r - d` on the dear one, `d = 0.824 sqrt(ln lambda)`, times `sigma_M` |
| the same or no thrust to one side at all, `lambda < 0` | skip every burn that points the wrong way and wait a turn (if `r >= abs(lambda)`) |
| no thrust to one side at all, `lambda > 0` | stop each burn `z sigma_M` before the target; the loss a turn is about the normal tail beyond `z` |
| the time of the passage must hold and no burn may be smaller than `m` | as in the next line, and burn also if the sideways part alone reaches `m` |
| the time of the passage must hold | add the sideways burn of the two numbers `phi` and `p` with `N = (1.68 d e / sigma_p)^(2/3)`; burn 16 to 26 h after perilune |
| chances more than an e-fold apart | add chances; no rule for the size makes up for it |
| two growing parts, or parts that do not grow must be held closely as well | a linear quadratic regulator with a low weight; the shortened burn does not add to it |
| a planned gap of `k` chances | before the gap use the growth up to the next chance, `lambda^(k + 1)` |
| chances fail at random, more than one in twenty | use `ln(lambda) (1 + p)/(1 - p)` in the place of `ln(lambda)`; below that change nothing |
| free choice of the place | the cheapest place depends on how old the data are, see the cutoff table |

### What the steps give together

Near-Moon orbit, a true extended filter in every ship, one 8 h pass that ends at the burn, full three-body equations (30 ships a seed, 56 turns, m/s a year; `benchmarks/station_keeping_true_filter.py`):

| Step added | flown, seeds 1 and 2 | law |
|---|---:|---:|
| burn at apolune, all of the asked burn | 0.438, 0.442 | |
| burn all of it, but only above the best threshold (1.11 `sigma_M`) | 0.415, 0.423 | |
| shorten the burn instead | 0.371, 0.377 | 0.372 |
| burn 26 h after perilune instead of at apolune | 0.337, 0.339 | 0.335 |
| wheel desaturations 6 to 12 h after perilune instead of around it | 0.226, 0.223 | 0.219 |
| (the last line with the best threshold / with all of the burn) | 0.248 / 0.266 | |

Standard errors are 0.004 to 0.010. The first steps cost nothing but software. Burning at 26 h needs the data at once (see the cutoff table), the last step wheels that hold the
momentum through perilune.

### Is it only the trigger?

No. Operations skip small burns, so the fair rival is the **best threshold**: burn everything above `b`, nothing below, `b` tuned for each case. Mean fuel in one growing coordinate, without random numbers (`benchmarks/station_keeping_trigger.py`);
`m` is the smallest burn, `s` the spread of the asked burn after a full correction:

| growth | `m / s` | best threshold against no threshold | **rule against best threshold** | rule against the least fuel |
|---:|---:|---:|---:|---:|
| 1.2 | 0 | -40 % | **-21 %** | 0.0 % |
| 1.5 | 0 | -19 % | **-18 %** | 0.0 % |
| 2.19 | 0 | -4.6 % | **-11.7 %** | 0.0 % |
| 2.19 | 1 | 0 | **-8.5 %** | +0.1 % |
| 2.19 | 2 | 0 | **-9.6 %** | +0.3 % |
| 2.19 | 3 | 0 | **-6.6 %** | +3.1 % |
| 3 | 0 | -1.3 % | **-7.3 %** | 0.1 % |
| 5 | 0 | -0.2 % | **-2.9 %** | 0.0 % |

"No threshold" means every burn that is allowed, that is all above `m`. In flight, near-Moon orbit: the threshold alone saves 5 %, the rule 11 % more than the best threshold (15 % against no threshold; 9 % with late pushes and the burn at 26 h). In the DE440 model (Gateway errors, 120 ships, 55 turns, same noise): all burns 0.787, best threshold of each turn 0.746 +- 0.009, rule 0.657 +- 0.009 m/s a year, that is 12.0 % less than the best threshold.
**The number to quote is that against the best threshold.** No other rule for the size of the burn can do much better in this model of one coordinate: the least fuel over all rules lies within 0.1 % of the rule if burns may have any size.

### Without a covariance

(`benchmarks/station_keeping_without_covariance.py`) Only the asked burns are needed. `d_k = M_k - lambda (M_before + burn_before)` with signs along the burn direction.

- *Size.* Keep a running mean of `d^2` with weight 0.1. If the first guess of `sigma_M` is wrong by a factor of two the
  first year costs up to 2.0 % more; with a doubling of the noise in mid-year up to 1.7 % (growth 2.19, 56 chances).
- *Health.* For a filter that knows its disturbances, successive `d` are uncorrelated. In the scalar tests a slow force
  missing from the filter gave correlations of 0.4 to 0.96 and an excess fuel of 11 % to a factor of 4.2.
- *Repair.* Then add `mean(d) / (lambda - 1)` to `M`, with a running mean of `d`. Weight 0.2 lowered the excess from
  34-50 % to 5 % (force as large as the fix error, memory of 10 e-folds) and from 54-80 % to 2-4 % (40 e-folds). For forces five
  times larger weight 0.4 is better (factor 2.5-4.2 to 1.04-1.19). **Do not use it if the correlation is near zero:**
  weight 0.2 then costs 13 to 21 %. The better cure is the force in the filter state.
- *Failure of the last two in the full flight.* Solar pressure of three times the nominal size, missing from the filter:
  the correlation stayed at 0.03, so the check is silent, and the repair did not help (0.489 against 0.484 m/s a year;
  0.422 with the force in the filter). What did show the fault was the size: the observed `sigma_M` was 0.76 cm/s and
  the filter claimed 0.50. **Compare the observed size with the claimed one first.**

### Which error costs how much

At a fixed place of the burn, `fuel^2` is a sum of variances. For the best filter the share of a source is also its
exact sensitivity: `d ln(fuel) / d ln(size) = share`, and the shares add to one (checked: 1.0000 to 1.0003). A source
cut to the size `a` leaves `fuel * sqrt(1 - (1 - a^2) * share)`; for halves this agreed with full recomputation
within 1.1 %.

| Plan (near-Moon orbit) | m/s a year | three pushes at perilune | push at the burn | solar pressure | radio errors | burn error |
|---|---:|---:|---:|---:|---:|---:|
| 8 h pass before an apolune burn, last push after the burn | 0.396 | 77 % | 16 % | 4 % | 2 % | 0.3 % |
| same, last push before the pass | 0.371 | 88 % | 5 % | 5 % | 2 % | 0.5 % |
| burn 26 h after perilune, last push before the pass | 0.334 | 77 % | 6 % | 10 % | 6 % | 0.6 % |
| continuous tracking, last push after the burn | 0.378 | 80 % | 16 % | 3 % | 0.1 % | 0.3 % |

With these published sizes better radio data cannot save much; the wheel desaturations near perilune can. Their price
follows the growing coordinate. All three moved together, burn at apolune:

| hours of the three pushes from perilune | -3, 0, +3 | 0, +3, +6 | +3, +6, +9 | +6, +9, +12 | none |
|---|---:|---:|---:|---:|---:|
| m/s a year | 0.371 | 0.340 | 0.243 | 0.224 | 0.122 |

So six to twelve hours of delay save 40 %; in the full equations 0.224 +- 0.008 (law 0.225), and 0.220 +- 0.005 (law
0.219) with the burn 26 h after perilune. That pushes near perilune are the harmful ones is **known**
(NTRS 20220019129 and arXiv 2502.05013), and a
budget by source with the desaturations at 83 % exists in HaloKeeping.jl. What is added is the price list along the orbit, the exact
sensitivity with a filter in the loop, and the gain of a delay. Whether the wheels
can hold the momentum so long is a question of the vehicle and is not answered here.
(`benchmarks/station_keeping_error_budget.py`)

### When to burn if the data end before the burn

AAS 24-151 closes the data 24 h before the burn. One 8 h pass a turn, last push before the pass, m/s a year
(14 burn hours tried for each row):

| data end before the burn | burn at apolune | best burn found | hours after perilune | burn 26 h after perilune |
|---:|---:|---:|---:|---:|
| 0 h | 0.371 | 0.323 | 20 | 0.334 |
| 6 h | 0.376 | 0.332 | 26 | 0.332 |
| 12 h | 0.386 | 0.339 | 32 | 0.367 |
| 24 h | 0.377 | 0.353 | 44 | **0.664** |

**Rule: begin the last pass about 12 h after perilune and burn as soon as the data can be used.** The pass must see what the
pushes near perilune did; a burn before that costs up to twice as much. Early is good because the deviation is still
small, but only after the look. With a true extended filter in the full equations the best burn for 24 h gave 0.364 +- 0.010 (law 0.354) and
the bad plan of that row 0.655 +- 0.016 (law 0.666), no ship lost.

### How far apart the burns may be

**At least one chance to burn per e-fold.** Fuel per e-fold in units of `sigma_M`, `x` e-folds between two chances:

| `x` | 0.4 | 0.8 | 1.5 | 2 | 2.5 | 3 |
|---|---:|---:|---:|---:|---:|---:|
| shortened burn | 1.47 | 1.68 | 2.23 | 2.88 | 3.85 | 5.33 |
| all of the burn | 2.21 | 1.98 | 2.32 | 2.92 | 3.87 | 5.34 |

Beyond two e-folds no rule helps; only more chances do. If every fix is as good as before, more chances are always better. If the tracking effort is fixed, so that the error of one fix grows with the root of their number, the best distance is
1.2 e-folds with the shortened burn (1.4 with all of it) and flat: 0.8 to 1.5 costs at most 5 % more. That about one characteristic time is best is **known** (Renault and Scheeres; Scheeres; Gustafson and Scheeres).

*A published case where this matters* (`benchmarks/station_keeping_vertical.py`). Phung and Shimane (arXiv 2610.10803, October 2026) hold eight Earth-Moon vertical orbits, seven of them with two chances a revolution, 2.9 to 3.1 e-folds apart (L1 1011 with four), each with an error of 10 km and
10 cm/s (three sigma, its case of high errors; that they are independent from chance to chance is assumed here, the study says it only of the components). Flown here in the three-body equations with a linear quadratic regulator of one weight for all orbits; median fuel in m/s a year / median of the largest deviation:

| orbit | published | flown, 2 | 4 | 8 | 4, same information | 8, same information |
|---|---:|---:|---:|---:|---:|---:|
| L1 1011, 24.7 d | 375.7 / 22360 km (**4 chances**) | 32.2 / 1588 km (20 of 60 lost) | 11.2 | 8.6 / 127 km | 15.8 | 17.2 |
| L1 1036, 23.5 d | 28.5 / 984 km | 26.9 / 1234 km | 11.4 | 8.9 / 123 km | 16.2 | 17.8 |
| L1 1072, 21.1 d | 31.2 / 5801 km | 27.2 / 1207 km | 12.4 | 9.7 / 108 km | 17.6 | 19.4 |
| L1 1113, 17.8 d | 35.5 / 865 km | 34.5 / 1273 km | 15.0 | 11.5 / 91 km | 21.3 | 23.0 |
| L2 977, 26.2 d | 31.8 / 1334 km | 31.1 / 1232 km | 11.1 | 8.5 / 123 km | 15.7 | 16.9 |
| L2 1011, 25.4 d | 30.6 / 1191 km | 29.8 / 1205 km | 11.0 | 8.5 / 119 km | 15.6 | 17.0 |
| L2 1036, 24.5 d | 29.0 / 1127 km | 28.0 / 1165 km | 11.0 | 8.6 / 116 km | 15.6 | 17.1 |
| L2 1072, 22.2 d | 26.4 / 1077 km | 25.5 / 1122 km | 11.3 | 8.9 / 106 km | 15.9 | 17.9 |

- The stability indices of the orbits agree with the catalogue to 0.02 %. For the six orbits whose reference needs no fuel (L1 1011 needs 328 m/s and L1 1072 7.9 m/s in 5.5 years) the flight with two chances lies 2 to 6 % below the published fuel. The weight was chosen among three on L2 1036, the published fuel was not used for the others. Sunlight, attitude errors
  and the ephemeris are left out here; the study finds that they add little.
- Four chances a revolution instead of two save about 60 % in the three-body model, and still about 40 % if all fixes of a revolution together may tell no more than the two did (its errors are then larger by the root of two). The deviations fall as well.
- **Against it at first sight:** the only published flight with four chances, L1 1011, is by far the dearest (375.7 m/s a year, 11.2 here). Its reference path in the ephemeris model is not ballistic and the study names the height of the orbit, which varies there, as a reason; the
  three-body model here has neither. Hence the next check.
- **The same in the DE440 model** (`benchmarks/station_keeping_vertical_ephemeris.py`: Earth, Sun, Jupiter, oblateness of the Moon, sunlight; two years, 60 ships, same regulator and weight), m/s a year:

  | orbit | published | 2 | 4 | 8 | 4, same information | 8, same information |
  |---|---:|---:|---:|---:|---:|---:|
  | L1 1011 | 375.7 (4 chances) | 26.4 | 10.4 | 8.3 | 14.7 | 16.6 |
  | L1 1036 | 28.5 | 25.5 | 10.6 | 8.5 | 15.0 | 17.0 |
  | L1 1072 | 31.2 | 25.6 | 11.6 | 9.2 | 16.4 | 18.4 |
  | L1 1113 | 35.5 | 31.8 | 13.7 | 10.8 | 19.4 | 21.7 |
  | L2 977 | 31.8 | 29.7 | 10.7 | 8.2 | 15.1 | 16.5 |
  | L2 1011 | 30.6 | 29.7 | 10.8 | 8.3 | 15.3 | 16.7 |
  | L2 1036 | 29.0 | 27.4 | 10.8 | 8.4 | 15.2 | 16.8 |
  | L2 1072 | 26.4 | 25.1 | 10.7 | 8.5 | 15.2 | 17.1 |

  No ship was lost. Four chances save 55 to 64 % against two, and 36 to 49 % at the same information; the median of the largest deviation falls from about 1000 km to 180-250 km (260-350 km at the same information). With two chances the six ballistic orbits lie 3 to 11 % below the published fuel (attitude and sunlight errors are left out, and
  the ships start on the reference). The shooting may move to a neighbour in the family: the heights are 1.02 to 1.18 times those of the three-body orbit. In this way L1 1011 too has a reference without fuel, for the 34 revolutions that were computed; the study asks for 5.5 years and
  keeps the turning points and the crossings of the path in boxes. Its price is therefore that of this path; whether a cheap path of 5.5 years exists inside the boxes was not tested here.
- *Not claimed:* that tracking and crews allow a burn every 3 to 6 days, or that an error of 10 km and 10 cm/s is independent from fix to fix that often.
- **Here the shortened burn does not help, and the reasons are known** (`benchmarks/station_keeping_vertical_reason.py`, linear maps, so no question of nonlinearity):
  1. With two chances a revolution the growth from one to the next is 18 to 23. There even the best cut saves less than 0.3 % (see the first section).
  2. Seven of the eight orbits have **two** growing parts, multipliers a revolution 310 to 465 and 3.3 to 13.9. The rule is for one. If only the first is held, the ships are gone after three revolutions.
  3. The eighth, L1 1113, has one growing part. There the rule does what it says: with eight chances the fuel for that part falls from 13.2 to 8.9 m/s a year, below the 11.4 of the regulator. But the parts that neither grow nor fall then walk at random, 20000 km (rms) after about 55 revolutions. Once a regulator holds them, its burns cost more than the cut saves.

  So the rule needs: **one growing part, and nothing else that must be held closely**. Check the multipliers first. On the near-Moon orbit the multipliers are -2.19, -0.46 and four of size one: one growing part.
  The parts of size one drift there too, but its errors are far smaller; no ship was lost in 400 turns with the phase held ("Holding the phase").

### When a burn is missed

(`benchmarks/station_keeping_missed_burn.py`; one growing coordinate, **numerical** unless said otherwise)

- **A planned gap.** Before `k` chances without a burn, burn down to `t sigma_M` with the growth up to the next chance, `t = 1.307 - 0.824 sqrt((k + 1) ln lambda)`, or to zero if that is negative; afterwards as usual. For growths of 1.2 to 3 and gaps of 1 to 3
  the extra fuel of the gap is within 1 % of the least over all rules, also those that change earlier or later burns (worst 0.95 % at a growth of 1.2; an independent program). Without the preparation the gap costs 9 to 29 % more. Extra fuel of one gap in `sigma_M`:

  | growth | 1 chance left out | 2 | 3 |
  |---:|---:|---:|---:|
  | 1.2 | 0.03 | 0.08 | 0.18 |
  | 1.5 | 0.17 | 0.59 | 1.43 |
  | 2.19 | 0.99 | 4.4 | 13 |
  | 3 | 2.9 | 15 | 56 |

  So one long gap costs far more than several short ones: each further turn multiplies the extra fuel by more than `lambda` (by 4.4 and 3.0 at 2.19).
- *Against a published table, nothing fitted.* AAS 18-388, Table 6, leaves out one, two or three burns of a year on the near-Moon orbit and burns all of the asked burn otherwise. The extra fuel is 0, 0.08 and 0.20 m/s there (100 runs each) and 0.01, 0.08 and 0.26 by the formula
  `c (sqrt(1 + lambda^2 + ... + lambda^(2k)) - k - 1)` with `c` the published mean burn and `lambda = 2.19` (**derived** for one growing coordinate and independent errors).
- *Flown* in the full three-body equations (near-Moon orbit, errors of the shortened flight, one gap in each 14 turns, 240 ships, 56 turns, none lost). Extra fuel of a gap in cm/s, flight / line:

  | chances left out | usual rule | prepared |
  |---:|---:|---:|
  | 1 | 1.10 +- 0.07 / 1.12 | 0.92 +- 0.07 / 0.97 |
  | 2 | 5.00 +- 0.18 / 4.96 | 4.14 +- 0.18 / 4.27 |
  | 3 | 14.8 +- 0.4 / 14.8 | 12.8 +- 0.4 / 12.8 |

- **Chances that fail at random**, each with probability `p`, unknown beforehand. Up to `p = 0.05` leave the rule as it is: at most 0.31 % above the least for growths up to 5. For `p = 0.2` it is 1.7 % above at a growth of 2.19 and 2.7 % at 3; with `ln(lambda) (1 + p)/(1 - p)` in the place of `ln(lambda)` at most 0.1 %
  for growths up to 3. Fuel against no failures:

  | growth | `p = 0.02` | 0.05 | 0.1 | 0.2 |
  |---:|---:|---:|---:|---:|
  | 1.5 | 1.01 | 1.02 | 1.04 | 1.09 |
  | 2.19 | 1.02 | 1.05 | 1.11 | 1.31 |
  | 3 | 1.03 | 1.09 | 1.22 | 1.77 |

  (An earlier version had 1.61 for the last number: the grid ended too early for such rare large deviations. An independent program found it.) The mean fuel is finite only if `p lambda < 1` (**derived**: the deviation left after a failed chance has grown by `lambda`, and `j` failures in a row have the probability `p^j`).
- *Known.* Shrivastava and Oguri (arXiv 2610.12906, October 2026, read in part) design feedback for missed thrust as a Markov jump system on the 9:2 orbit with guarantees and find that long outages matter more than frequent ones. The factor `lambda` a turn is the reason. A place of the burn before a gap was
  not found in two searches.

### When a burn may not be small

Published studies leave out burns below 3 cm/s. With the asked burn `a`, the smallest burn `m` and the cut `t sigma_M`
(`benchmarks/station_keeping_smallest_burn.py`):

- **Burn only if `a >= t sigma_M + 0.6 m`, and then `max(a - t sigma_M, m)`.** For growths of 1.3 to 8 a turn and `m` up to 2.6 `s` (`s` is the
  standard deviation of the asked burn after a full correction, `s = sigma_M sqrt(lambda^2 - 1)`) this lies within 2.1 % of the least fuel
  by dynamic programming. Leaving out burns below `m` and burning all of the others costs 10 to 16 % more than the least on the Gateway orbit and 3 to 75 % more elsewhere.
- *Why.* Without the limit the cost to go has the slope one at the cut. A burn of `m` pays if the mean slope over it exceeds one, so
  for small `m` its middle lies at the cut: `a = t sigma_M + m/2` (**derived** to first order; 0.6 is a **numerical** correction for larger `m`).
- *Price.* On the Gateway orbit a limit of `0.5 s` costs 1.4 %, `s` 9 %, `1.5 s` 23 %, `2.6 s` 62 %. Three cm/s are about `2.6 s` for a burn 26 h after perilune.
- **Turn the burn instead of making it too large.** If `m` is a limit of the hardware, point the burn so that only `a` acts on the growing part
  (`a <= m`, burn if `a >= t sigma_M + m/2`). At growth 2.19 this saves up to 5 % more, at 3.0 12 %, and what is left of the burn is free to steer the phase. For
  growths up to 3 the rule is within 2.2 % of the least fuel; for 5 and 8 it is not good (11 and 34 % above).

Status: the least fuels are **numerical**. That a threshold can lower the fuel, with a best value of 0.75 to 1.25 cm/s, is **known**
(Davis et al. 2022, NTRS 20220010495); that a tilted impulse of the smallest size makes any smaller move was found earlier in this repository
(`../certified-fuel-floor/PERIODIC_IMPULSE_CONTROL.md`); rules that order nothing or at least a smallest amount are known in inventory theory (Zhao and Katehakis 2006, abstract read only).

### Holding the phase

The shortened burn leaves the time of the perilune passage free. In the second half of a year it is off by 3 to 4 h (rms). Two numbers hold it
(`benchmarks/station_keeping_phase.py`):

1. `phi`, how many hours the last passage was late; `p`, how much the period will be too long, from the energy after the growing part is taken care of.
2. Ask for the change of period `-(sqrt(2)/N) p - phi/N^2` and give it by a burn at right angles to the growing direction, along the speed.
   `N` is the number of turns in which an error dies out.

m/s a year / phase error (rms, h), Gateway errors for each axis, 60 ships, the sideways part only in turns that burn anyway:

| burn after perilune | phase free | `N = 20` | `N = 10` | `N = 5` |
|---:|---:|---:|---:|---:|
| 16 h | 0.641 / 3.0 | 0.689 / 0.98 | 0.732 / 0.37 | 0.807 / 0.13 |
| 26 h | 0.641 / 3.0 | 0.702 / 0.98 | 0.755 / 0.36 | 0.847 / 0.12 |
| 44 h | 0.666 / 3.3 | 0.780 / 1.04 | 0.878 / 0.38 | 1.040 / 0.12 |
| 78 h (apolune) | 0.711 / 3.5 | 1.083 / 1.10 | 1.359 / 0.40 | 1.783 / 0.13 |

A sideways burn changes the energy in proportion to the speed, and the ship is slowest at apolune. So one place serves both parts: 16 to 26 h after perilune (16 h is 2 to 5 % cheaper than 26 h if the data are there in time).

**How to choose `N`** (`benchmarks/station_keeping_phase_setting.py`). Let `sigma_p` be the change of the period in one turn that nobody foresaw (rms, hours) and `e` the phase error that is allowed (rms, hours):

`N = (1.68 d e / sigma_p)^(2/3)`, `d` the share of the turns that have a burn, because the loop leaves the error `sigma_p N^(3/2) / (8^(1/4) d)`.

`sigma_p` needs no flight. A push changes the period in proportion to **its size times the speed at that moment**, so `sigma_p = kappa sqrt(sum (speed x push)^2)` with one constant `kappa` of the orbit; an error of the position enters in the same way.
Here `sigma_p` is 0.018 to 0.020 h, nearly all of it from the pushes at perilune, where the ship is fastest. They are the dear ones for the phase as they are for the fuel.

- *Status.* The formula is **derived** for large `N` (elementary: two integrators with a damping of 0.7; if only the share `d` of the turns corrects, damping and spring are both `d` times weaker). Against the 12 flights with the sideways part only in burning turns (`d` about 0.75), nothing fitted: with `d = 1` the predicted error is 0.86 to 1.09 times the flown one, for `N` from 5 to 20
  and all four places of the burn. A simulation of two coordinates also gives the extra fuel, 0.92 to 1.25 times the flown one.
- *Half of `N`* cost 1.65 to 1.9 times the extra fuel in these flights and left a third of the error; so half of the error costs about 1.5 times the extra fuel.
- *Later pushes help twice.* By the formula the pushes at 6, 9 and 12 h after perilune instead of around it leave 0.52 of `sigma_p`, hence half of the phase error at the same `N`; the fuel falls by 40 % (see the price list above). The phase part was not flown.
- *It is an estimate, not a bound.* If the idle turns are independent, the exact error is 0.65 to 1.21 times the formula for `N` from 4 to 20 and `d` from 0.35 to 1, and the ratio goes to one for large `N`. It fails if idle turns come in long runs (50 on, 50 off: 9 times
  at `N = 4`, 3 times at `N = 10`) or if burns are left out just when the phase error is large: then there is no settled error at all. Both came from a search for counterexamples by a second model.
- *With a smallest burn* many turns pass without a burn. In a simulation of two coordinates with `d` from 0.36 to 0.80 and `N` from 4 to 10 the error was 0.78 to 0.95 of the formula; without `d` it was up to 2.6 times as large as predicted.

**What is known.** Davis, Khoury and Howell (NTRS 20200000733) and Davis et al. (NTRS 20220010495) hold the phase by aiming at a share `W` of the time error
`H` turns ahead, find by trial that burns at apolune are dear and those at true anomalies of 160 degrees (26 h after perilune) and 200 degrees are good, that 160 degrees is best if the data end less than 20 h before the burn, and tune
`W = 0.3`, `H = 6.5`. What the two numbers add is the reason and the setting: that aim is the same feedback with `sqrt(2)/N = W` and `1/N^2 = W/H`, which
agree for `W = 2/H`. For `H = 6.5` that is 0.31. *Limits of this remark:* it holds for an aim in every turn; the first study aims in every second one.

**Their algorithms flown here** (`benchmarks/station_keeping_smallest_burn_flight.py`, same error reading as in the checks below, nothing tuned, 120 ships, two years, smallest burn 3 cm/s):

| study and scheme | published, m/s a year | flown here |
|---|---:|---:|
| 2020: apolune, no phase control | 0.87 | 0.83 |
| 2020: apolune and 26 h in turn, phase held | 0.98 | 0.87 |
| 2022: true anomaly 200 degrees, phase held | 1.25 | 1.13 |

| fuel, m/s a year / phase error, rms | published rule | turned burn, two numbers | |
|---|---:|---:|---:|
| 2022, 200 degrees, smallest burn 3 cm/s | 1.13 / 0.22 h | 1.00 / 0.23 h | -11 % |
| 2022, 26 h after perilune, 3 cm/s | 0.82 / 0.18 h | 0.73 / 0.24 h | -11 % |
| 2022, 200 degrees, 1 cm/s | 1.08 / 0.12 h | 0.93 / 0.15 h | -14 % |
| 2022, 26 h, 1 cm/s | 0.65 / 0.07 h | 0.58 / 0.14 h | -11 % |
| 2020, their two places against 26 h alone, 3 cm/s | 0.87 / 0.24 h | 0.72 / 0.24 h | -18 % |

Standard errors are up to 0.011. `N` was chosen so that the phase errors come close (4 at 200 degrees, 5 at 26 h); the published numbers `W` and `H` were not retuned. The phase errors of a row are not equal: at 1 cm/s and in the second row the turned burn holds the phase a little looser, which is part of its saving. The largest phase error
was 1.2 h with the turned burn and 0.7 h with the published rule. The place of the burn (26 h, data to the burn) saves more than the rule.

**Against the newest published scheme** (`benchmarks/station_keeping_two_burn_flight.py`). Sanaga, Park, Girard and Howell (AAS 26-789, 2026) fly 192 ships for 400 turns with a smallest burn of 3 cm/s and report the total fuel and the mean over the ships of the largest time error at perilune.
The same errors, turns and measures here, but in the three-body problem and without the error of insertion. m/s in 400 turns / minutes; no ship was lost:

| | true anomaly 200 degrees | 160 degrees |
|---|---:|---:|
| published, present scheme | 8.72 / 51 | |
| published, their two burns, sixth perilune | 8.59 / 20 | |
| present scheme flown here, exact aim | 8.49 / 28 | 6.02 / 24 |
| **present scheme flown here, with its tolerance** | **9.06 / 51** | |
| turned burn, two numbers, `N = 6` | 6.83 / 67 | 5.22 / 50 |
| the same, `N = 4` | 7.40 / 41 | 5.48 / 31 |
| the same, `N = 3` | 8.05 / 30 | 5.80 / 23 |
| **either part may start a burn**, `N = 8` | 6.74 / 67 | 5.12 / 61 |
| the same, `N = 6` | 7.11 / 41 | 5.23 / 37 |
| the same, `N = 4` | **7.87 / 22** | **5.53 / 19** |

- *Either part may start a burn:* burn also if the sideways part alone reaches the smallest burn. For 0 to 6 % more fuel at the same `N` the largest time error falls by 26 to 45 %. So with a smallest burn use `a >= t sigma_M + 0.6 m` **or** `sideways part >= m`.
- *The published time error is that of its tolerance.* The targeter there stops once the time at the seventh perilune is within 15 minutes of its aim, and the aim takes away 0.3 of the error; so nothing happens until the error is 15 / 0.3 = 50 minutes. With this, nothing tuned, the flight gives 51.3 minutes against 51.2 published, and 9.06 m/s
  against 8.72 (+4 %); with an exact aim it was 28 minutes.
- *In the same model:* against the present scheme with its tolerance the rule with `N = 6` needs 22 % less fuel and holds the time better (41 against 51 minutes). Against the exact aim, which is the fairer rival, `N = 4` needs 7 to 8 % less at a time error that is a fifth smaller.
- *The formula for `N` here.* A loop with the same `sigma_p` and share of burning turns, idle turns at random, predicts the largest error in 400 turns: flown over predicted is 0.68 to 1.24 for the turned burn and 0.50 to 0.98 if either part may start a burn. So take `N` from the formula as a first value and fly it.
- *Not claimed:* that it beats their two burns. The models differ and their scheme was not flown here.
- *Known:* that the time may start a burn of its own. Shimane, Ho and Weiss (MERL TR2024-109 and TR2026-004) use separate triggers for the velocity and the time of perilune. A formula for the setting was not found in the parts read.

### When one side is dear

The Webb telescope cannot push well toward the Sun: such a burn needs three times the size (Petersen, NTRS 20190028877, "200 % increase"). Its burns are
aimed so that the next one is again away from the Sun, by taking the largest possible light pressure in the forecast (Logan et al. 2024, NTRS 20230018630).
How far should the aim be shifted? The answer depends on the sign of the multiplier.

**Positive multiplier: a deviation stays on its side** (halo orbits like that of the telescope; `benchmarks/station_keeping_dear_side.py`)

- **Burn down to `(R - d) sigma_M` on the cheap side and to `(R/r - d) sigma_M` on the dear side, `d = 0.824 sqrt(ln lambda)`.** Fuel: the usual law with `R` in the place of 1.307. A negative second place means: a burn to the dear
  side goes beyond the target.

| dear burn costs `r` times | 1 | 1.5 | 2 | 3 | 4 | 6 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `R` | 1.307 | 1.578 | 1.773 | 2.042 | 2.227 | 2.472 | 2.754 |
| middle of the two places, the shift of the aim | 0 | 0.26 | 0.44 | 0.68 | 0.84 | 1.03 | 1.24 |
| fuel against `r = 1` | 1 | 1.21 | 1.36 | 1.56 | 1.70 | 1.89 | 2.11 |

  For growths from 1.01 to 8 and `r` up to 10 the rule is within 0.13 % of the best two places. The fuel is within 1.1 % for `r` up to 3 and growths up to 4, and 2.2 % at 8; for `r = 10` it is up to 6.3 % too low. With equal places `r = 3` costs 26 to 28 % more.
- *The limit of many chances* (**derived**, as for `r = 1`, see Why): burns begin at `R sigma_M` on the cheap side and at `R sigma_M / r` on the dear one, and the least fuel per e-fold is
  **`R sigma_M`, the distance at which the cheap burns begin.** For `r = 1` this is `K = 1.3069`. So `K` is a distance: hold the ship that far away and burn off its growth.
- *Only one side possible* (**derived** for the size, **numerical** for the loss): stop every burn `z sigma_M` before the target. The fuel is `z (lambda - 1) sigma_M` a turn and
  the chance to lose the ship in a turn 0.7 to 1.4 times the normal tail beyond `z` (`z` from 3 to 5, growths 1.1 to 4; the fuel is within 6 %, for growths from 1.5 within 2.2 %). All noise
  still to come, carried back to now, has the standard deviation `sigma_M`: that is why the same number appears again.
- *With a smallest burn as well* (`benchmarks/station_keeping_rule.py` as one function, checked in `benchmarks/station_keeping_rule_checks.py`): for `r` up to 3, `m` up to `s` and growths up to 4 within 2.8 % of the least fuel; beyond that not good enough to
  recommend it (12 % at `2.6 s`, 37 % for `r = 6`).
- *Flown* on a halo orbit at the Sun-Earth L2 point in the full three-body equations with sunlight (`benchmarks/station_keeping_dear_side_flight.py`; 180 days, multiplier 1423, 200 ships, 98 burns
  21 days apart, nothing tuned). Areas of 105 to 163 square metres and the velocity and burn errors from Dichmann et al. 2014; **assumed:** 6200 kg, 2 km of position error, and an area that is unknown at the burn, uniform between its limits
  and constant for one week or for three. m/s a year:

| dear burn costs | area stays for | largest area assumed, burn all | mean area, burn all | mean area, equal places | the rule | law |
|---:|---|---:|---:|---:|---:|---:|
| 1 | 1 week | 1.64 | 0.52 | 0.43 | 0.43 | 0.43 |
| 3 | 1 week | 1.64 | 1.04 | 0.86 | **0.68** | 0.67 |
| 1 | 3 weeks | 1.64 | 0.84 | 0.70 | 0.70 | 0.67 |
| 3 | 3 weeks | 1.66 | 1.69 | 1.40 | **1.07** | 1.05 |

  Standard errors are up to 0.014, no ship was lost, the flights of the rule lie 0.4 to 4 % above the law. Taking the largest area avoids nearly all dear burns (0.3 and 3.5 % of the chances) but pays for it at every burn: it
  aims 2.6 to 4 `sigma_M` away where 0.68 is enough (numbers of the one-coordinate estimate in `station_keeping_dear_side.py`). The planning budget of 2014 was 2.43 m/s a year. The operators have since lowered their
  coefficient of the light pressure (slides of 2024, NTRS 20240004205), which goes in this direction. In practice the attitude plan of the next week is known, which lowers all columns. So this is **no statement about the fuel of the telescope**.
- *Not tested:* the real pointing limits, orbit and attitude plan.
- **The two places in the limit are known in substance.** Lemma 2.1 of Alvarez (arXiv 1803.03464, read 22 December 2026) gives the mean cost of any two reflecting barriers for a general drift and general prices, and its first-order conditions
  `C(a, b) = c(b) + q_d mu(b) = c(a) - q_u mu(a)`. Without a running cost and with `mu(x) = l x` they say that the two barriers stand as `1 : r` and that the least fuel is `R sigma_M` per e-fold. Minimising that formula gives the same `R` and `R/r` to 8 digits for `r` = 1, 2, 3 and 10 (a test in `tests/test_station_keeping_rule.py`).
  What does not follow from there: that these barriers beat every other rule (Theorem 2.3 there needs `c + q_d mu` to have a lowest point, which fails without a running cost; the proof is below), the shift `d` for burns at separate times, and the use for burn directions.

**Negative multiplier: a deviation changes sides every turn** (the near-Moon orbit, `-2.19`; `benchmarks/station_keeping_wait_a_turn.py`)

- **Wait a turn.** A dear burn of size `u` can always be replaced by `|lambda| u` to the cheap side one turn later, and the state is then the same. So **if `r >= |lambda|` a dear burn is never needed**, and the price `r` drops
  out, even if it is infinite: a ship that can push to one side only is not lost. **Derived**, for every rule and every noise that does not depend on the burn, exact for one growing coordinate. Conditions: `r` is at least the
  growth of *each* turn, not of the mean one; no limit on the size of a burn; the last chance is left out. For `r < |lambda|` and normal noise dear burns do occur; with other noise they need not (counterexample below). The
  dynamic program agrees: dear burns appear in exactly those of 42 cases with `r < |lambda|`.
- *Rule.* Burn only to the cheap side, `max(a - (1 - ln|lambda|) sigma_M, 0)`. Within 0.23 % of the best place for `|lambda|` from 1.1 to 4 (a **numerical** fit).
  *Reason:* such a ship has a chance every second turn. For a growth near one the best place is that of the usual rule with the growth of two turns, `1.307 - 0.824 sqrt(2 ln|lambda|)`, and the fuel a turn is `C(2x)/2`; this holds within 0.4 % of the fuel
  for `|lambda|` up to 1.5 (0.7 % at 1.8), above that the ship does better, since a burn can overshoot on purpose.
- *Price against two equal sides:* 3 % at 1.1, 9 % at 1.3, 15 % at 1.5, **34 % at 2.19**, 44 % at 2.6, 69 % at 4. On the Gateway orbit stopping at zero costs 1 % more, so there the rule is simply: **skip every burn that points the wrong way.**
- *Flown* in the full three-body equations (160 ships, 112 turns, errors of the shortened flight): 0.948 +- 0.008 m/s a year by the law 0.958, against 0.695 and 0.713 with both sides. No ship was lost.
  What it buys: the ship never has to turn around for a burn, or half of the thrusters may fail. Two searches found no source that says this; the sign change itself is well known.
- *Where it applies:* all unstable near-Moon members of the Earth-Moon L2 family that were computed (periods 6.1 to 9.3 days, `station_keeping_family.py`) have multipliers from -1.5 to -3.05. The large halo orbits (from 10.8 days) have positive ones:
  there the rule with two places applies.

## Findings

| | Statement and conditions | Status | What it changes in the manuscript | With an orbit determination author |
|---|---|---|---|---|
| A.1 | With `h` the variance of the forecast, the floor holds for coloured disturbances that the filter models, and is reached. If the filter does not model them, its own claimed floor is wrong (0.57 against 4.3 in one case), while the floor from the true `h` was never beaten. The mismatch costs 0 to 460 % fuel. | derived in outline; numerical, 27 cases | Replaces the assumption of white innovations; answers `FAILURE_REGIMES` no. 7 for biases with a prior law | Strong: solar pressure belongs in the filter state, not in white process noise |
| A.2a | Unit: growth rate `l`, effect `c`. For **every** causal tracking and control rule that keeps the ship, `fuel * sqrt(information) >= 1.552 l^1.5 / c` without process noise. | certified (1.500, 1.524, 1.538, 1.546, 1.5526 with finer cells) | New theorem candidate, a joint floor | Strong |
| A.2b | Evenly spaced passes reach 1.676, tracking on demand 1.561 by dynamic programming in steps of 0.006 e-folds and 1.559 carried to step zero. Floor and best rule thus leave 0.4 % open, and even passes lose 8 %. (An earlier version of this log had 1.570 and 1.555 from two coarser programmes that were not kept.) With disturbances (`q` from 0 to 10) even passes with the shortened burn cost 5.6 to 6.1 % more than the joint floor. | numerical (`benchmarks/station_keeping_adaptive_tracking.py`) | "Plan passes in advance; little is lost" | Strong |
| A.3 | `fuel per e-fold = K F(x) sigma_M`, `K = 1.30693`, `sigma_M` taken right after the fix, `F = 1 + x/4 + o(x)`. | derived below; numerical (0.250000 extrapolated by a separate program) | Explains the finite spacing | Neutral |
| B.1 | The Earth-Moon L2 family (all 32 stored orbits with one growing mode, multiplier 1194 to -1.5, floor 0.75 to 0.08 m/s a year) follows `K * (e-folds a year) * sigma` within -0.5 % and +18 %. The noise term changes little (0.25 to 0.53 cm/s), the e-folds a year fall from 175 on the largest halo to 20 to 53 near the Moon. | numerical (`benchmarks/station_keeping_family_line.py`) | Replaces a table by one line | Neutral |
| C.1 | Near-Moon orbit, radio tracking with published errors: of 969 plans with three 8 h passes a turn the best and the worst differ by a factor 2.04 in fuel (0.384 to 0.782). The forecast error **at the burn** ranks them (rank correlation 1.00), the general velocity error does less well (0.71). One 8 h pass that ends at the burn needs 0.396 m/s a year with the push after the burn, continuous tracking 0.378. | numerical; three plans flown in the full equations | Practical section | Very strong |
| C.1b | Wheel desaturation before the last pass instead of after the burn saves 6 %. A burn 26 h after perilune with a pass right before it needs 0.334 m/s a year, at apolune 0.371. More burn chances add little: the best of the plans tried with two to five chances needs 0.319. | numerical, linear model; burn at 26 h flown | Practical section | Strong |
| D.1 | The place of the burn is `1.307 - 0.824 sqrt(ln lambda)`, both numbers from equations. Growths 1.01 to 8. | derived near one; numerical beyond, excess at most 0.07 % | Replaces the search for the best cut by one line | Neutral |
| D.2 | A side that costs `r` times as much: places `R - d` and `R/r - d`, least fuel `R sigma_M` per e-fold. Multiplier positive. | derived near one; numerical (54 cases, 0.13 %); attacked by a second program; flown at Sun-Earth L2 | New section: unequal directions | Strong: light pressure and attitude plan enter `sigma_M` |
| D.3 | Multiplier negative and `r >= |lambda|`: no burn to the dear side is ever needed. One-sided thrust costs 34 % on the Gateway orbit. | derived, exact for one growing coordinate; exact exchange checked; flown | New short proposition, near-Moon orbits only | Neutral |
| D.4 | Smallest burn `m` up to `2.6 s`: burn from `t sigma_M + 0.6 m` on, at least `m`; within 2 % of the least fuel. | half of `m` derived to first order, 0.6 numerical | Extends the part on smallest impulses | Neutral |
| D.5 | The phase is held by two numbers with one setting `N`, cheapest 16 to 26 h after perilune; three published schemes reproduced within 11 % (two rows of a fourth study missed by 21 to 23 %), 11 to 18 % saved at a similar phase error (up to twice as large in one row). | numerical, flown; places and scheme known before | Practical section | Strong |
| D.6 | Chances must lie within about one e-fold. On vertical orbits a study of October 2026 with chances three e-folds apart needs about 2.5 times the fuel of four chances a revolution, 1.7 times at equal information. | numerical, flown in the three-body and the DE440 model; the one published flight with four chances follows a dear path; the principle known | An example of what the law is good for | Strong |
| D.7 | Before a planned gap of `k` chances the growth up to the next chance belongs into the rule; failures at random below 5 % change nothing. A published table of skipped burns follows from one formula. | numerical (12 gaps, 25 cases at random); formula derived; one published table; flown | Practical section | Neutral |
| D.8 | The setting of the phase control follows from the allowed error, `N = (1.68 d e / sigma_p)^(2/3)`, and `sigma_p` from speed times push. | derived for large `N`; 0.86 to 1.09 of 12 flights, 0.5 to 1.24 of 12 others with a smallest burn; an estimate, not a bound | Replaces a tuned weight | Good |
| D.9 | Against the best tuned threshold the rule saves 12 % on the near-Moon orbit (9 to 12 % flown, the last in the DE440 model), 7 to 10 % with a smallest burn of one to three spreads. It needs one growing part and nothing else held closely; vertical orbits break both. | numerical | The number for a fair comparison, and the condition of use | Strong |
| D.10 | With a smallest burn either part, the growing one or the phase, may start a burn: 0 to 6 % more fuel, 26 to 45 % smaller largest time error at the same `N`. Same model and errors as AAS 26-789: 7 to 8 % less fuel than the present scheme with an exact aim, 22 % less than with its tolerance. | numerical, flown in the three-body problem; separate triggers are known (MERL) | Practical section or a paper of its own | Neutral |

## Search for counterexamples

A second model got the statements about the dear side, the turn to wait and the smallest burn, without the scripts of this folder, and wrote its own codes to break them (own quadrature, policy iteration, linear programs on
scenario trees, exact arithmetic for the exchange). This is a numerical attack, not a review by a person.

- *Dear side, growths 1.1 to 4, `r` up to 3* (an earlier form of the rule, a fitted cut about a shifted aim)*:* holds; worst excess of the rule 0.24 %, worst error of the law 1.4 % (`r = 2.6`, between two values of the table). At a growth of 1.01 the excess is 1.3 %.
- *Limit of many chances:* `1.30693` and `2.04249` for `r = 1` and 3 confirmed.
- *Wait a turn:* 7454 exchanges in exact arithmetic, no increase; 60 scenario trees with heavy tails, correlation and changing growth, no gain from dear burns. **Refuted as first written:** "for `r < |lambda|` dear burns occur" is
  false for general noise. For `lambda = -2` and noise of -1 (chance 0.8) or 4 (chance 0.2) the best rule leaves `-1/3`, costs 1 a turn and never burns to the dear side, for any `r`. Also found: with growths of 1.2 and 3 in turn and
  `r = 2.2` a ban of dear burns costs 10 % more; so the condition is on the largest growth.
- *One side, rule `1 - ln|lambda|`:* worst excess 0.23 %; at a growth of 8 it is 0.7 %.
- *Smallest burn:* worst excess 1.94 % at `m = 2.6 s` and growths near 2.3. The limit on `m` is needed: 3.4 % at `3 s`, 5 % at `3.5 s`.
- *A later round on the planned gap, the random misses and the setting of the phase* **refuted four numbers as first written**: "within 0.5 %" for the gap (0.95 %), "9 to 27 %" (29 %), "0.03 %" and "2 %" for `p = 0.2` (0.1 % and up to 2.7 %), and "the formula errs on the safe side" for the phase. The text above has the corrected ones.
- *Does the flight leak the truth into the burn?* `tests/test_station_keeping_no_leak.py` moves the true ships after the last data: state estimate, burn and fuel stay the same to the last bit, while the same move of the estimate changes them. The forecast error comes from a filter along the reference and
  never sees a flown state; it includes the disturbances to come. The median squared error of the filter over its covariance is 6.3 to 6.6 (6.35 expected). This is no line-by-line review by a person.

## Checks outside the linear model

| Test | Law | Flight | To zero |
|---|---:|---:|---:|
| Full three-body equations, range and range-rate filter, one 8 h pass a turn | 0.372 | 0.372 +- 0.007 | 0.447 +- 0.006 |
| Same, other seed | 0.372 | 0.373 +- 0.010 | |
| Same, cut from observed changes only | 0.372 | 0.375 +- 0.007 | |
| Same, skip rule of 0.5 cm/s | 0.372 | 0.428 +- 0.007 | |
| Same, desaturations three times larger | 1.074 | 1.089 +- 0.034 | 1.302 +- 0.031 |
| Same, burn 26 h after perilune | 0.335 | 0.332 +- 0.009 | 0.402 +- 0.011 |
| Same, that burn, cut from observed changes only | 0.335 | 0.353 +- 0.009 | |
| Same, solar pressure three times larger, observed changes | 0.430 | 0.422 +- 0.013 | |
| Same, three passes evenly placed | 0.405 | 0.399 +- 0.009 | |
| Same, three passes right after the burn | 0.793 | 0.797 +- 0.023 | |
| Same, burn 44 h after perilune, data end 24 h before | 0.354 | 0.364 +- 0.011 | |
| DE440 model, L2 halo, chance every 24 h | 0.844 | 0.841 +- 0.020 | 1.182 |
| Same over 400 days | 0.851 | 0.848 +- 0.008 | 1.187 |
| DE440 model, L2 halo, chance every 48 h | 1.012 | 1.012 +- 0.026 | 1.165 |
| DE440 model, **9:2 near-Moon orbit**, Gateway errors, burn each apolune, 120 ships | 0.662 | 0.657 +- 0.009 | 0.787 +- 0.007 |

The near-Moon orbit was built in the DE440 model by multiple shooting (`benchmarks/station_keeping_near_moon_ephemeris.py`; 65 turns, gaps
below 1e-6 km, perilune 3202 to 3542 km). Its
growth changes from turn to turn, 0.51 to 1.01 e-folds with mean 0.76; each turn uses its own cut. The prices of the pushes, 2.40, 3.99 and
1.93, are those of the three-body orbit (2.41, 4.07, 1.93). A constant share of 0.8 needed 0.699 +- 0.008. The law for burning everything is 0.800. The errors are given
in the frame that does not turn, see "The frame of the velocity error".

**Is the cut of each turn good enough when the growth changes?** Yes. With the 55 turns of this orbit the least fuel by dynamic programming
is 0.6769 m/s a year. The formula with the growth and the forecast error of each turn gives 0.6773, one constant cut from the mean growth 0.6835 (1 % more),
burning everything 0.8037. With growths drawn at random between 0.1 and 1.5 or 0.3 and 2.0 e-folds and variances that vary by a factor
of 15, far harsher than any orbit here, the formula lies 0.6 % and 0.3 % above the least fuel and the best constant cut 13 % and 9 %. (Linear, `benchmarks/station_keeping_changing_growth.py`)

All in m/s a year, none lost: 24 to 40 ships for 56 turns (radio), 133 days or 400 where noted (DE440, L2 halo), 120 ships for 55 turns (DE440, near-Moon). The law has no fitted constant.
The targeter aims six crossings ahead; with four, part of the neutral motion enters the burn and the fuel rose by up to 8 %.

**With a true extended filter** (`benchmarks/station_keeping_true_filter.py`): every ship carries its own covariance along its own estimate, range and
range-rate are not linearised, the station is chosen by the ship's own clock. 30 ships, 56 turns, m/s a year, none lost:

| Burn, data | law | flight |
|---|---:|---:|
| apolune, pass ends at the burn, two seeds | 0.372 | 0.371 +- 0.010, 0.377 +- 0.009 |
| same, all of the asked burn | | 0.438 +- 0.010 |
| 26 h after perilune, pass ends at the burn, two seeds | 0.335 | 0.337 +- 0.008, 0.339 +- 0.007 |
| 44 h after perilune, data end 24 h before | 0.354 | 0.364 +- 0.010 |
| 26 h after perilune, data end 24 h before | 0.666 | 0.655 +- 0.016 |

The filters are consistent (median NEES of 7 states 6.3 to 6.5, expected 6.35; NIS 1.41 to 1.44, expected 1.39; 1.55 for the pass across perilune in the
last row). The cut uses the forecast error of the linear filter along the reference, the same for all ships. With the older filter of fixed
gains the last plan had lost all 24 ships; that was a fault of the filter and not of the law.

*Hours.* The model has hourly steps, and perilune lies in the middle of one. Pushes named -3, 0 and +3 h act at -2.5, +0.5 and +3.5 h,
and a burn named 26 h is made 25.6 h after perilune.

**Published numbers predicted without a fit** (`benchmarks/station_keeping_published_checks.py`). The independent
package HaloKeeping.jl (H. Alshammari, December 2026) uses the same orbit. Its numbers against the growing mode alone:

| Errors, all of the deviation burned | published (m/s a year) | `sqrt(2/pi) s` | published / predicted |
|---|---:|---:|---:|
| position 1.5 km | 0.227 | 0.231 | 0.98 |
| velocity 0.8 cm/s | 0.254 | 0.259 | 0.98 |
| navigation 1 km and 1 cm/s | 0.355 | 0.359 | 0.99 |
| four desaturations of 1 cm/s | 0.754 | 0.772 | 0.98 |
| all errors of the Gateway set | 0.832 | 0.846 | 0.98 |

| Best tuned linear rule there | published | least fuel of the law | published / least |
|---|---:|---:|---:|
| navigation 1 km and 1 cm/s | 0.312 | 0.302 | 1.03 |
| all errors of the Gateway set | 0.732 | 0.712 | 1.03 |

So none of its controllers lies below the floor, and the best one is 3 % above. The shortened burn, flown here in the full
equations with the Gateway set (240 ships, 56 turns, `benchmarks/station_keeping_shortened_flight.py`):

| Rule | flown here | law | published there |
|---|---:|---:|---:|
| all of it | 0.844 +- 0.006 | 0.832 | 0.829 |
| 0.8 of it | 0.739 +- 0.006 | | 0.732 (best tuned rule) |
| shortened, cut computed beforehand | **0.700 +- 0.006** | 0.698 | |

The law is taken for 56 burns that start at zero deviation, which lowers it by 1.8 % (all) and 2.1 % (shortened). The 99 % fuel falls from
1.03 to 0.87. So the shortened burn saves 17 % against the full one and 5 % against a tuned constant share, without tuning. The package
has errors of sunlight and insertion that are left out here; they are 0.1 % of its budget.

The same package gives the cost of burning everything at eleven places of the turn (navigation error of 1 km and 1 cm/s only), from
0.352 at phase 0.2 to 0.577 at phase 0.45, near perilune. `sqrt(2/pi) s` with the prices of this orbit gives all eleven: published / predicted
lies between 0.987 and 0.993.

Its own budget gives the desaturations 83 % of the squared burns, and
moving the last push before the last pass saved 5.2 % there (0.804 to 0.762), against 6.3 % here.

arXiv 2502.05013 gives the cost with one, two and three desaturations near perilune. If the squares of the fuels add and
the price list of the orbit is right, the first two costs fix the third: 184.8 predicted against 186.8 cm/s published for its
predictive controller, 154.6 against 155.3 for its crossing targeter. *Assumption:* the cases are 0, then 330 and 0, then
330, 0 and 30 degrees, read from the layout of its Table I.

**Published Monte Carlo** (AAS 18-388, Table 2 and 3; 56 burns a year; `benchmarks/station_keeping_published_replay.py`, 120 ships in the
three-body problem, m/s a year):

| Rule | published | velocity error in the frame that does not turn | in the turning frame |
|---|---:|---:|---:|
| burn all above 0.15 cm/s | 1.95 (1.6 skipped) | 1.966 +- 0.024 (1.6) | 2.159 +- 0.024 (1.5) |
| burn all above 3 cm/s | 1.84 (25.7) | 1.791 +- 0.026 (27.5) | 1.964 +- 0.027 (25.7) |
| earlier fixes blended in, burn all | | 1.469 +- 0.018 | 1.604 +- 0.018 |
| same, shortened | | **1.301 +- 0.019** (law 1.298) | 1.400 +- 0.020 (law 1.400) |

*Assumptions:* the error vectors of the table have a normal size in a random direction (read per axis, the floor would be above the
published mean). The study does not say in which frame the velocity error is given. The turning frame was tried first here and the other one only after the first
column differed by 11 %, so the agreement is not a blind prediction. *Caution:* that study draws an independent
error at each burn, so most of the gain is from blending, which a real filter already does. The shortening alone gives 11 to 13 %.

**The frame of the velocity error.** An independent error of place and velocity is not the same thing in two frames that turn against
each other, since the velocities differ by `w x r`. At the apolune of the near-Moon orbit one kilometre costs 0.476 cm/s if the
velocity error is given in the turning frame and 0.222 cm/s if it is given in the frame that does not turn. For 10 km and 10 cm/s
the least fuel changes by 7 %. HaloKeeping.jl uses the turning frame and the numbers above fit with that. A study should name the frame; a filter
covariance carries the correlation and has no such ambiguity.

**A published table of six orbits, nothing fitted** (`benchmarks/station_keeping_orbit_table.py`). AAS 17-395 [REF-GUZZETTI-ETAL-2017, Table 4]: mean yearly fuel of the crossing
targeter in an ephemeris model, 500 runs each, for a quiet ship and for a noisy one with small pushes every few minutes to hours. Here
`sqrt(2/pi) s` from the growing mode of each orbit in the three-body problem, m/s a year:

| perilune (km) | growth a turn | quiet: published / predicted | noisy: published / predicted | least fuel by the law, noisy |
|---:|---:|---:|---:|---:|
| 2100 | 1.47 | 0.13 / 0.138 | 1.10 / 1.03 | 0.68 |
| 3200 | 2.17 | 0.19 / 0.191 | 1.26 / 1.30 | 1.09 |
| 4500 | 2.64 | 0.21 / 0.218 | 1.41 / 1.46 | 1.30 |
| 5000 | 2.76 | 0.22 / 0.224 | 1.45 / 1.50 | 1.35 |
| 5960 | 2.94 | 0.22 / 0.229 | 1.54 / 1.55 | 1.42 |
| 6500 | 3.00 | 0.22 / 0.229 | 1.56 / 1.57 | 1.43 |

All twelve lie within 6.3 %. Without burns below 0.15 cm/s, as in the paper, the quiet ship lies within 3.1 % (0.126, 0.184, 0.214, 0.220, 0.226, 0.226) and the noisy one as before.
The error of the orbit enters once a turn here. That is what steps 5 to 8 of the algorithm in the paper say (read on 22 December): the burn is computed from the true state, then the error is added to it. As an error of knowledge, new at each burn, it would cost
8 to 28 % more than the table for the quiet ship. One point stays open: equation 14 of the paper reads like an error for each axis, and that would raise the quiet ship by a factor of 1.7. The reading of the errors (random direction, velocity error in the frame that does not turn) was taken over from the AAS 18-388
replay and not changed for this table; the published numbers were in sight when the program was written. What the shortened burn can save is largest for
the lowest orbit, 35 %, where the growth is small, and 9 % for the highest.

**Two more published costs, linear model, nothing fitted.** The group of Davis puts the three desaturations at the true anomalies 330, 0 and 30 degrees
(AAS paper of Williams, Howell and Davis, 2023), which is within 20 minutes of perilune. With a smallest burn of 3 cm/s and burns at apolune the model gives
0.79 to 0.81 m/s a year against 0.73 published in NTRS 20220019129, and 0.80 to 0.81 against 0.87 in NTRS 20200000733 (one year, no phase
control). One lies above and one below, by up to 11 %. *Correction:* an earlier reading with pushes three hours apart gave 0.74 for the first and looked
like a hit; the hours were not those of the group.

**Published costs compared on 22 December, nothing fitted** (`benchmarks/station_keeping_literature_checks.py`, m/s a year).

*Loiter study* of Davis and others (IAC-24-C1.7.10, NTRS 20250009009), Case 1, 56 turns, flown here with 96 ships in the three-body problem. The published points were read from Figures 8 and 9.

| burn at (true anomaly) | smallest burn (cm/s) | fuel: published / flown | burns left out: published / flown |
|---:|---:|---:|---:|
| 200 | 0 | 1.33 / 1.32 | 1 % / 0 % |
| 200 | 1 | 1.24 / 1.27 | 34 % / 34 % |
| 200 | 2 | 1.29 / 1.28 | 52 % / 50 % |
| 200 | 3 | 1.43 / 1.40 | 59 % / 57 % |
| 200 | 5 | 1.70 / 1.66 | 65 % / 63 % |
| 200 | 8 | 2.07 / 2.00 | 72 % / 69 % |
| 200 | 10 | 2.35 / 2.21 | 76 % / 73 % |
| 200 | 15 | 3.02 / 2.77 | 78 % / 77 % |
| 160 | 3 | 1.05 / 1.01 | |
| 180 | 3 | 1.72 / 1.64 | |

The standard errors are 0.01 to 0.04. Up to 5 cm/s the difference is at most 2.5 %, at 15 cm/s 9 %, with the published value above. The cheapest smallest burn, 1 to 2 cm/s, is the same. *Assumptions:* three pushes at perilune carry the variance of the five of the study,
whose places it does not give; sunlight is left out. Its largest time error is 50 min in the table and 40 here.

*Optical navigation*, arXiv 2512.01182v4, Table 6, burns at apolune. The paper gives the velocity error as 3 cm/s in the text and 5 cm/s in its Table 5, and neither frame nor axes. Each burn sees a new error, so a rule that burns everything pays for two fixes, `sqrt(lambda^2 + 1)` in
place of `lambda`. With 3 cm/s, a random direction and the turning frame that gives 0.79, with the error of sunlight 0.83, against 0.84 published (case 1A). The area of the ship is not given; that of arXiv 2502.05013 was taken. This reading was picked from eight after the comparison, so it shows
that the number is possible and is no prediction. Three of the eight readings have a least fuel above the published 0.77 and are excluded.

**Not reproduced.** The same table, cases 1C: for burns that aim at the edge of a tolerance of 10, 20 and 30 m/s its cost rises, 1.06, 1.50 and 1.94. Flown here (96 ships, 60 turns, three-body problem) the same rule needs 0.55, 0.50 and 0.57 in the turning frame and 0.43, 0.44 and 0.55 in the other; the line
model gives 0.54, 0.50, 0.54 and 0.43, 0.43, 0.50. A ship that sits at the edge all the time needs 0.21 more for each 10 m/s; the table rises by 0.44. No error of the size of the noise explains that.

**Not reproduced.** arXiv 2502.05013v2, Table III and IV: from its own errors (Tables I and II) the model gives 0.53, 0.67 and 0.77 for one, two and three pushes with all of the burn made, against 1.12, 1.36 and 1.55 for its crossing control. That is a factor of 2.12, 2.04 and 2.02. The *ratios* agree, as shown above for the
same table; the level does not. The authors name one cause that is missing here, the drift of the phase.

*Correction.* An earlier version compared with cases 1C by flights whose script was not kept (0.40, 0.47, 0.56 in the DE440 model) and said that the trend agrees. By the flights above it does not. The first draft of the new script had two errors, both found because its fuel fell below the least fuel: half of
the ships skipped their turn, since the search for the next apolune found the present one, and each new fix was counted once in place of twice. The other scripts that search for an apolune were checked: all of them pass perilune first. `tests/test_station_keeping_literature_checks.py` guards both points.

*Multipliers.* arXiv 2504.12470 gives -2.1783 and -0.4591 for its 9:2 orbit; here they are -2.1891 and -0.4568.

**Not reproduced.** AAS 20-642, Table 2: with errors of 10 km and 10 cm/s (three sigma) and no other error than 0.03 cm/s of the burn the study needs 0.91 m/s a year
on the orbit with 3200 km, only 5.7 times its value for errors ten times smaller. The flight here gives 1.96, ten times. The row with small errors agrees better (0.16 against 0.196), and so does the
price of a tight phase at apolune (a factor of 1.9 in both).

## Why

**Expansion of `F`.** Let `D` be Dawson's integral and `V' = 2 D`, so `V''/2 + y V' = 1`. Between two chances
the mean of `V` rises by exactly `x`, whatever the position. If the rule cuts to `B` and `H` is the overshoot, then in
the steady state `x = E[V(B+H) - V(B)]`, and the fuel per e-fold is `E[H] / x`. As `D <= D_max`, it is at
least `1/(2 D_max) = b`, for any `x`. For small steps `s`, `s^2 = (e^(2x)-1)/2`, the overshoot is that of a
Gaussian walk with `E H^2/(2 E H) = rho s`, `rho = 0.5826`, and `E H^3/(3 E H) = (rho^2 + 1/4) s^2`. Then
`x / E[H] = 2 D(B + rho s) + (s^2/4) D''(B) + ...`. The best `B` is `b - rho s`, and with
`D''(b) = -2 D_max` the ratio is `1 + s^2/4 = 1 + x/4`. 

*The moments of the overshoot converge.* Before a cut the walk stands at `a y <= a B` and must pass `B`, so the step `Z`
must exceed a level not below `-(a-1)B/s = -O(s)`. The normal law is log-concave, so the moments of the excess of `Z` over
a level fall as the level rises; hence `E[H^p | past] <= s^p E[(Z+1)^p | Z > -1]` for small `s`, uniformly. Start at the
cut. The drift in one step is `O(s^2)`, small against the step `s`, so for a fixed number `L` of steps the scaled path tends
in law to the driftless Gaussian walk. That walk needs more than `L` steps with probability `O(L^-1/2)`. Those paths
contribute at most that share times the uniform bound. First `s -> 0`, then `L -> infinity`: the moments of `H/s` tend
to those of the ladder height. Its two ratios are `0.5826` and `0.5826^2 + 1/4` (checked to ten digits from the
Wiener-Hopf formula). A limit is enough here: at the best `B` the second-order term depends only on the difference of the
two ratios, and a `B` farther than a large multiple of `s` from `b` costs more than `s^2`.

**Dear side.** Let `W' = 2 D + k exp(-y^2)`; `W` solves the same equation as `V`. With `A = max W'` and `B = max(-W')` a burn `u` to the cheap side
lowers `W` by at most `A u`, one to the dear side by at most `B u`. Choose `k` with `B = r A`: then the fuel per unit of growth is at least `1/A`. Holding `y` between the two places of the maxima reaches
it. There `W'' = 0`, and the equation leaves `y W' = 1`: hence `y_R = 1/A`, `y_L = 1/B = y_R / r`, and `sqrt(2) y_R` is the fuel per e-fold in `sigma_M`.

**The rule of one e-fold.** Scheeres and Renault (cited here after the thesis of Gustafson, Michigan; see also ADR-0601) find a best spacing of the burns of about one characteristic time. That holds if all of the asked burn is made: with `sigma_M` fixed the
fuel per e-fold is `sqrt(2/pi) sqrt(exp(2x) - 1)/x`, least at `x = 0.80` with 1.98. With the shortened burn it is `1.307 (1 + x/4 + ...)`: there is no best spacing, more chances are always
better, but between `x = 0.8` and many chances only 22 % can be gained.

**Joint floor.** `P` is the variance of the estimate `z`, `r = z/sqrt(P)`, `s = ln P`. A function `V(r, s)` with
`V_s >= rho/2`, `V_s - (V_rr + r V_r)/2 <= exp(-s)` and `|V_r| <= exp(s/2)` gives
`fuel + information >= rho` for any rule; scaling gives `fuel * sqrt(information) >= 2 (rho/3)^1.5`.
A linear programme finds `V`; its solution is read as rational numbers, and the Bernstein coefficients of every
inequality in every cell are tested exactly. Outside the box `V` is extended by formulas that need only convexity at the
lower edge and `V_rr + r V_r >= rho` at the upper edge, both tested exactly. The mean of `V` must stay bounded above,
which holds if the mean deviation grows slower than time (`V <= C + |z| + sqrt(P)`). The stochastic integral is a
submartingale and not only a local one: `e^-t z` minus the discounted burns has quadratic variation at most `P0`, so the positive
part of `V` has an integrable maximum when mean fuel and information are finite. A second program, written separately with
its own evaluation of `V` and of the three extensions, found no violation (size 14 x 14). (`benchmarks/station_keeping_joint_floor.py`)
What the literature has on this question is in [JOINT_FLOOR_LITERATURE.md](JOINT_FLOOR_LITERATURE.md).

**One burn chance a turn.** All fixes between two chances act as one, so the table is exact whatever the
tracking. On 120 random plans the line agrees with the full recursion within 0.17 %.

## Numbers without a stored record

These came from probe scripts outside the repository; a reader cannot rerun them from here. They need a script before they go into a paper:

- the radio flights with fixed gains (0.447, 0.372, 0.332, 0.220) in the first table of "Checks outside the linear model" (the flights with the true extended filter are stored);
- the last remark under "Against the newest published scheme" (flown over predicted largest time error);
- AAS 20-642 under "not reproduced", "Two more published costs", and the single tests 5.96 / 6.92 and 8.06 / 7.52 on L1 1036;

A.1, the slope of A.3 and the 1.676 of even passes are stored in `station_keeping_coloured_noise.json`.
The 969 plans of C.1 are stored in `station_keeping_radio_year.json` under `search` (`--part schedules --search`),
the plans of C.1b in `station_keeping_error_budget.json` under `chances`.

## Limits

- One growing mode, and it is the only part held closely (the vertical orbits show what happens otherwise). Several modes and pointing limits that change along the orbit are not covered.
- Known forces cost fuel that the law does not count. The published budget of the Webb telescope is of this kind:
  its spread over 10.5 years (3.4 %) is half of what uncertainty alone would give (7 %). It is not a test of the law.
- Missed chances (see also "When a burn is missed"): 10 % missed cost 4 % at a growth of 1.5, 11 % at 2.2, 15 % at 2.5. If the missed share times
  `lambda^2` passes one, the variance has no limit.
- Errors of the burn of 5 % cost less than 1 %.
- Radio model: three stations (Goldstone, Madrid, Canberra) on a rotating Earth, the best placed one each hour, a new
  range bias for each pass; no media, station or clock errors. The lowest elevation used is 1.9 degrees and 3.5 % of the hours lie
  below 10 degrees.
- The flights lie between -5 % and +5 % of the law. A separate port of the radio flight (30 ships) gave 0.354 +- 0.007 for the
  first line; the mean of the four seeds flown is 0.371 against 0.372.
- Range and range-rate have no light time, no averaging within the hour and no elevation mask. Pointing errors and the 30 % mass error
  of the source are left out.
- Muralidharan, Weiss and Kalabic (MERL TR2020-006, read in part) report 0.05 to 0.13 m/s a year for near-Moon orbits and
  0.35 to 0.45 for halos with a perilune of 24,300 to 51,117 km. The trend is that of the family here; the noise differs,
  so it is no test.
- HaloKeeping.jl gives the mean yearly fuel of a linear rule in closed form up to one integral. It states no lower bound, no best cut and no
  shortened burn (its derivations were read in full). arXiv 2502.05013 has none either.
- The fuels here are not those of a flight. CAPSTONE needed about 1.8 m/s for 154 days near the Moon, six burns in 23 turns (Advanced Space, update of 17 April 2023), that is about 4.3 m/s a year, with a raised smallest burn because of a thruster valve. Its errors are not published in what was read, so nothing was computed for it.
- The search for precursors is not complete. Read in part: Huang and Zhu (arXiv 2012.14925), quadratic cost, waiting time
  independent of the state; arXiv 2606.31396, information needed for stability, no cost in the part read.
