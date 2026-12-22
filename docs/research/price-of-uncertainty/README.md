# The price of uncertainty in station keeping

Research log of the night of 22 December 2026, on the local branch `station-keeping-uncertainty`.
Labels: **derived** (argument written here, not reviewed by a person), **certified** (derived, and every inequality
that a computer had to test was tested in rational arithmetic, without rounding), **numerical**, **open**. Nothing
here is proved in Lean.

## The method in five lines

At each chance to correct, ask the usual targeter for its burn, then shorten it.

1. `M` is the burn that the targeter asks for, with the best estimate of the state.
2. `sigma_M` is the standard deviation of that number: the error of the orbit solution **and** all
   disturbances still to come, each carried to the burn. Without a covariance, take the root mean square
   `d` of the changes `M_now - lambda * (M_before + burn_before)`; then `sigma_M = d / sqrt(lambda^2 - 1)`.
3. `lambda` is the growth of a deviation from one chance to the next, `x = ln(lambda)`.
4. Burn `|M| - t * sigma_M` in the direction asked for; if that is negative, do not burn.
   `t = 1.134 * lambda^-0.935` (within 1.2 % for `lambda` from 1.1 to 4.5).
5. Mean fuel per chance: `C * sigma_M`, `C = 1.3069 * x * exp(0.2586 x + 0.0673 x^2)` (within 0.35 % for
   `x` from 0.02 to 2).

| growth per chance | `C` | cut `t` | chances used | burn to zero | best skip rule | best partial burn |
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
orbits). On the 9:2 orbit 1 cm/s of burn at apolune is worth about 24 m/s of the target velocity 6.5 turns ahead, so the best cut for a forecast error of
0.5 cm/s is a tolerance of about 6.5 m/s. Tolerances of this kind are in use: search summaries of Thompson, Bolliger, Re and Davis
(AIAA 2022-2275, full text **not read**) speak of 0.45, 2 and 5 m/s. What is offered here is the value.

### What the steps give together

Near-Moon orbit, radio filter, one 8 h pass that ends at the burn, flown in the full three-body equations (24 ships, 56 turns, m/s a year):

| Step added | flown | law |
|---|---:|---:|
| burn at apolune, all of the asked burn | 0.447 +- 0.006 | |
| shorten the burn | 0.372 +- 0.007 | 0.372 |
| burn 26 h after perilune instead of at apolune | 0.332 +- 0.009 | 0.335 |
| wheel desaturations 6 to 12 h after perilune instead of around it | 0.220 +- 0.005 | 0.219 |

The first two steps cost nothing but software. The third needs the data at once (see the cutoff table), the fourth wheels that hold the
momentum through perilune.

### Without a covariance

Only the asked burns are needed. `d_k = M_k - lambda (M_before + burn_before)` with signs along the burn direction.

- *Size.* Keep a running mean of `d^2` with weight 0.1. If the first guess of `sigma_M` is wrong by a factor of two the
  first year costs up to 1.6 % more; with a doubling of the noise in mid-year up to 1.5 % (growth 2.19, 56 chances).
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

## Findings

| | Statement and conditions | Status | What it changes in the manuscript | With an orbit determination author |
|---|---|---|---|---|
| A.1 | With `h` the variance of the forecast, the floor holds for coloured disturbances that the filter models, and is reached. If the filter does not model them, its own claimed floor is wrong (0.57 against 4.3 in one case), while the floor from the true `h` was never beaten. The mismatch costs 0 to 460 % fuel. | derived in outline; numerical, 27 cases | Replaces the assumption of white innovations; answers `FAILURE_REGIMES` no. 7 for biases with a prior law | Strong: solar pressure belongs in the filter state, not in white process noise |
| A.2a | Unit: growth rate `l`, effect `c`. For **every** causal tracking and control rule that keeps the ship, `fuel * sqrt(information) >= 1.552 l^1.5 / c` without process noise. | certified (1.500, 1.524, 1.538, 1.546, 1.5526 with finer cells) | New theorem candidate, a joint floor | Strong |
| A.2b | Evenly spaced passes reach 1.676, the best adaptive rule that was simulated 1.570, about 1.555 after extrapolation in the time step (two separately written dynamic programmes). Floor and rule thus leave 1.2 % open, and even passes lose 8 %. With disturbances (`q` from 0 to 10) even passes with the shortened burn cost 5.6 to 6.1 % more than the joint floor. | numerical | "Plan passes in advance; little is lost" | Strong |
| A.3 | `fuel per e-fold = K F(x) sigma_M`, `K = 1.30693`, `sigma_M` taken right after the fix, `F = 1 + x/4 + o(x)`. | derived below; numerical (0.250000 extrapolated by a separate program) | Explains the finite spacing | Neutral |
| B.1 | The Earth-Moon L2 family (26 orbits, multiplier 1194 to -1.5, floor 0.75 to 0.08 m/s a year) follows `K * (e-folds a year) * sigma` within -0.5 % and +18 %. The noise term changes little (0.25 to 0.53 cm/s), the e-folds fall from 175 to 25. | numerical | Replaces a table by one line | Neutral |
| C.1 | Near-Moon orbit, radio tracking with published errors: of 969 plans with three 8 h passes a turn the best and the worst differ by a factor 2.04 in fuel (0.384 to 0.782). The forecast error **at the burn** ranks them (rank correlation 1.00), the general velocity error does less well (0.71). One 8 h pass that ends at the burn needs 0.396 m/s a year with the push after the burn, continuous tracking 0.378. | numerical; three plans flown in the full equations | Practical section | Very strong |
| C.1b | Wheel desaturation before the last pass instead of after the burn saves 6 %. A burn 26 h after perilune with a pass right before it needs 0.334 m/s a year, at apolune 0.371. More burn chances add little: the best of the plans tried with two to five chances needs 0.319. | numerical, linear model; burn at 26 h flown | Practical section | Strong |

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
| DE440 model, L2 halo, chance every 24 h | 0.844 | 0.841 +- 0.020 | 1.183 |
| Same over 400 days | 0.851 | 0.848 +- 0.008 | 1.187 |
| DE440 model, L2 halo, chance every 48 h | 1.012 | 1.012 +- 0.026 | 1.165 |
| DE440 model, **9:2 near-Moon orbit**, Gateway errors, burn each apolune, 120 ships | 0.662 | 0.657 +- 0.009 | 0.787 +- 0.007 |

The near-Moon orbit was built in the DE440 model by multiple shooting (`benchmarks/station_keeping_near_moon_ephemeris.py`; 65 turns, gaps
below 1e-6 km, perilune 3202 to 3542 km). Its
growth changes from turn to turn, 0.51 to 1.00 e-folds with mean 0.76; each turn uses its own cut. The prices of the pushes, 2.41, 3.99 and
1.93, are those of the three-body orbit (2.41, 4.07, 1.93). A constant share of 0.8 needed 0.699 +- 0.008. The law for burning everything is 0.800. The errors are given
in the frame that does not turn, see "The frame of the velocity error".

**Is the cut of each turn good enough when the growth changes?** Yes. With the 55 turns of this orbit the least fuel by dynamic programming
is 0.6769 m/s a year. The formula with the growth and the forecast error of each turn gives 0.6770, one constant cut from the mean growth 0.6835 (1 % more),
burning everything 0.8037. With growths drawn at random between 0.1 and 1.5 or 0.3 and 2.0 e-folds and variances that vary by a factor
of 15, far harsher than any orbit here, the formula lies 0.5 % and 0.2 % above the least fuel and the best constant cut 13 % and 9 %. (Linear, probe script.)

All in m/s a year, 24 to 40 ships for 56 turns (radio) or about a year (DE440), none lost. The law has no fitted constant.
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

**A published table of six orbits, nothing fitted** (`benchmarks/station_keeping_orbit_table.py`). AAS 17-395, Table 4: mean yearly fuel of the crossing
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

All twelve lie within 6 %. The reading of the errors (random direction, velocity error in the frame that does not turn) was taken over from the AAS 18-388
replay and not changed for this table; the published numbers were in sight when the program was written. What the shortened burn can save is largest for
the lowest orbit, 35 %, where the growth is small, and 9 % for the highest.

**Two more published costs, linear model, nothing fitted.** The group of Davis puts the three desaturations at the true anomalies 330, 0 and 30 degrees
(AAS paper of Williams, Howell and Davis, 2023), which is within 20 minutes of perilune. With a smallest burn of 3 cm/s and burns at apolune the model gives
0.79 to 0.81 m/s a year against 0.73 published in NTRS 20220019129, and 0.80 to 0.81 against 0.87 in NTRS 20200000733 (one year, no phase
control). One lies above and one below, by up to 11 %. *Correction:* an earlier reading with pushes three hours apart gave 0.74 for the first and looked
like a hit; the hours were not those of the group.

**Not reproduced.** arXiv 2512.01182, Table 6: for burns that aim at the edge of a tolerance of 10, 20 and 30 m/s its cost rises, 1.06, 1.50 and 1.94 m/s
a year. Flown here in the DE440 model with its navigation error (5 km, 3 cm/s, random direction) the same rule needs 0.40, 0.47 and 0.56, and burning
everything 0.59 against its 0.83. The trend agrees and follows from the model: a cut far above `t sigma_M` lets the deviation sit
at the edge and grow, and that costs in proportion to the tolerance. The level does not agree. The paper does not state frame, axes or the independence of the errors.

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

**One burn chance a turn.** All fixes between two chances act as one, so the table is exact whatever the
tracking. On 120 random plans the line agrees with the full recursion within 0.17 %.

## Limits

- One growing mode, thrust in any direction. Several modes, one-sided thrusters and pointing limits are not covered.
- Known forces cost fuel that the law does not count. The published budget of the Webb telescope is of this kind:
  its spread over 10.5 years (3.4 %) is half of what uncertainty alone would give (7 %). It is not a test of the law.
- Missed chances: 10 % missed cost 4 % at a growth of 1.5, 11 % at 2.2, 15 % at 2.5. If the missed share times
  `lambda^2` passes one, the variance has no limit.
- A smallest burn of one `sigma_M` costs 4 to 6 %, errors of the burn of 5 % less than 1 %.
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
- The search for precursors is not complete. Read in part: Huang and Zhu (arXiv 2012.14925), quadratic cost, waiting time
  independent of the state; arXiv 2606.31396, information needed for stability, no cost in the part read.
