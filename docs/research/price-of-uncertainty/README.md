# The price of uncertainty in station keeping

Research log of the night of 22 December 2026, on the local branch `station-keeping-uncertainty`.
Labels: **derived** (argument written here, not reviewed by a person), **certified** (inequality checked
between grid points, in floating point), **numerical**, **open**. Nothing here is formally proved.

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
standard deviation. Tolerances of this kind are in use: search summaries of Thompson, Bolliger, Re and Davis
(AIAA 2022-2275, full text **not read**) speak of 0.45, 2 and 5 m/s. What is offered here is the value.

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

## Findings

| | Statement and conditions | Status | What it changes in the manuscript | With an orbit determination author |
|---|---|---|---|---|
| A.1 | With `h` the variance of the forecast, the floor holds for coloured disturbances that the filter models, and is reached. If the filter does not model them, its own claimed floor is wrong (0.57 against 4.3 in one case), while the floor from the true `h` was never beaten. The mismatch costs 0 to 460 % fuel. | derived in outline; numerical, 27 cases | Replaces the assumption of white innovations; answers `FAILURE_REGIMES` no. 7 for biases with a prior law | Strong: solar pressure belongs in the filter state, not in white process noise |
| A.2a | Unit: growth rate `l`, effect `c`. For **every** causal tracking and control rule that keeps the ship, `fuel * sqrt(information) >= 1.549 l^1.5 / c` without process noise. | certified in floating point (1.501, 1.524, 1.538, 1.549 with finer cells); the check of the outer extension is on a grid | New theorem candidate, a joint floor | Strong |
| A.2b | Evenly spaced passes reach 1.676, the best adaptive rule about 1.554 to 1.57 (two separately written dynamic programmes, extrapolated in the time step). With disturbances (`q` from 0 to 10) even passes with the shortened burn cost 5.6 to 6.1 % more than the joint floor. | numerical | "Plan passes in advance; little is lost" | Strong |
| A.3 | `fuel per e-fold = K F(x) sigma_M`, `K = 1.30693`, `sigma_M` taken right after the fix, `F = 1 + x/4 + o(x)`. | derived below, one lemma left; numerical (Richardson 0.2500) | Explains the finite spacing | Neutral |
| B.1 | The Earth-Moon L2 family (26 orbits, multiplier 1194 to -1.5, floor 0.75 to 0.08 m/s a year) follows `K * (e-folds a year) * sigma` within -0.5 % and +18 %. The noise term changes little (0.25 to 0.53 cm/s), the e-folds fall from 175 to 25. | numerical | Replaces a table by one line | Neutral |
| C.1 | Near-Moon orbit, radio tracking with published errors: of 969 plans with three 8 h passes a turn the best and the worst differ by a factor 2.05 in fuel. The forecast error **at the burn** ranks them (rank correlation 1.00), the general velocity error does not (0.70). One 8 h pass that ends at the burn needs 0.410 m/s a year, continuous tracking 0.379. | numerical; three plans flown in the full equations | Practical section | Very strong |
| C.1b | Wheel desaturation before the last pass instead of after the burn saves 6 %. The burn may lie anywhere from 40 to 90 h after perilune within 4 %. | numerical, linear model | Practical section | Strong |

## Checks outside the linear model

| Test | Law | Flight | To zero |
|---|---:|---:|---:|
| Full three-body equations, range and range-rate filter, one pass a turn, seed 1 | 0.373 | 0.374 +- 0.009 | 0.440 |
| Same, seed 2 | 0.373 | 0.385 +- 0.009 | 0.443 |
| Same, cut from observed changes only | 0.373 | 0.377 +- 0.009 | |
| Same, desaturations three times larger | 1.080 | 1.099 +- 0.031 | 1.281 |
| Same as seed 1, three passes evenly placed | 0.412 | 0.427 +- 0.015 | |
| Same, three passes right after the burn | 0.800 | 0.837 +- 0.017 | |
| DE440 model, L2 halo, chance every 24 h | 0.844 | 0.841 +- 0.020 | 1.183 |
| DE440 model, L2 halo, chance every 48 h | 1.012 | 1.012 +- 0.026 | 1.165 |

All in m/s a year, no ship lost in 24 to 40. The law has no fitted constant.

**Published Monte Carlo** (AAS 18-388, Table 2 and 3; 56 burns a year). Flown here with its errors in the
three-body problem: burn to zero 2.29 against the published 1.95 m/s, skipped 1.4 against 1.6; threshold 3 cm/s
2.12 against 1.84, skipped 23.9 against 25.7. With the earlier fixes blended in and the burn shortened 1.44.
*Assumption:* the error vectors of the table have a normal size in a random direction. Read per axis, the floor
would be 2.4 and above the published mean. *Caution:* that study draws an independent error at each burn, so most
of the gain (2.29 to 1.65) is from blending, which a real filter already does. The shortening alone gives 13 %.

## Why

**Expansion of `F`.** Let `D` be Dawson's integral and `V' = 2 D`, so `V''/2 + y V' = 1`. Between two chances
the mean of `V` rises by exactly `x`, whatever the position. If the rule cuts to `B` and `H` is the overshoot, then in
the steady state `x = E[V(B+H) - V(B)]`, and the fuel per e-fold is `E[H] / x`. As `D <= D_max`, it is at
least `1/(2 D_max) = b`, for any `x`. For small steps `s`, `s^2 = (e^(2x)-1)/2`, the overshoot is that of a
Gaussian walk with `E H^2/(2 E H) = rho s`, `rho = 0.5826`, and `E H^3/(3 E H) = (rho^2 + 1/4) s^2`. Then
`x / E[H] = 2 D(B + rho s) + (s^2/4) D''(B) + ...`. The best `B` is `b - rho s`, and with
`D''(b) = -2 D_max` the ratio is `1 + s^2/4 = 1 + x/4`. Left to show: the moments of the overshoot converge.

**Joint floor.** `P` is the variance of the estimate `z`, `r = z/sqrt(P)`, `s = ln P`. A function `V(r, s)` with
`V_s >= rho/2`, `V_s - (V_rr + r V_r)/2 <= exp(-s)` and `|V_r| <= exp(s/2)` gives
`fuel + information >= rho` for any rule; scaling gives `fuel * sqrt(information) >= 2 (rho/3)^1.5`.
A linear programme finds `V`; Bernstein coefficients bound it in each cell.

**One burn chance a turn.** All fixes between two chances act as one, so the table is exact whatever the
tracking. On 120 random plans the line agrees with the full recursion within 0.23 %.

## Limits

- One growing mode, thrust in any direction. Several modes, one-sided thrusters and pointing limits are not covered.
- Known forces cost fuel that the law does not count. The published budget of the Webb telescope is of this kind:
  its spread over 10.5 years (3.4 %) is half of what uncertainty alone would give (7 %). It is not a test of the law.
- Missed chances: 10 % missed cost 4 % at a growth of 1.5, 11 % at 2.2, 15 % at 2.5. If the missed share times
  `lambda^2` passes one, the variance has no limit.
- A smallest burn of one `sigma_M` costs 4 to 6 %, errors of the burn of 5 % less than 1 %.
- Radio model: one pass bias, noise and geometry from a rotating Earth; no media, station or clock errors.
- The flights lie up to 5 % above the law, never clearly below it.
- Muralidharan, Weiss and Kalabic (MERL TR2020-006, read in part) report 0.05 to 0.13 m/s a year for near-Moon orbits and
  0.35 to 0.45 for halos with a perilune of 24,300 to 51,117 km. The trend is that of the family here; the noise differs,
  so it is no test.
- The search for precursors is not complete. Read in part: Huang and Zhu (arXiv 2012.14925), quadratic cost, waiting time
  independent of the state; arXiv 2606.31396, information needed for stability, no cost in the part read.
