# Rules compared under the same conditions

Program `benchmarks/station_keeping_fair.py`, record `benchmarks/results/station_keeping_fair.json`.
It replaces the conclusions of [BASELINE_COMPARISON_REPORT.md](BASELINE_COMPARISON_REPORT.md), whose densest chances were
called hourly but came every 1/300 of a revolution.

## Conditions, the same for every rule

| Item | Value |
| --- | --- |
| Time | Physical hours. Fixes every hour (the revolution is split into whole steps of 0.99 to 1.00 h) |
| Fixes | 1 km and 1 cm/s per axis, one standard deviation, equal per fix |
| Random acceleration | 1e-7 m/s², new every hour |
| Chances of a correction | One per 24 h (23.7 h L2, 23.9 h L1, 22.5 h near the Moon) |
| Smallest impulse | 1 mm/s; also 10 mm/s on the L2 halo. A smaller command is not flown |
| Errors of the engine | 0.33 mm/s per axis, 0.5 %, 0.17°, one standard deviation; the filter does not see them |
| Duration | Two years, the first quarter not counted |
| Accuracy | Mean square position error at all hours, all ships, including the error of the estimate |
| Escape | Farther than 100 km from the orbit at any counted hour |
| Numbers | Settings from 100 ships with seed 1. Results from 1000 ships with seed 2, the same for all rules |

Each rule has one free number. For each wanted RMS the number is interpolated in the sweep and flown again. Where a rule
cannot be made as loose as wanted, its cheapest more accurate setting is taken. Where
it cannot be as accurate as wanted there is a "–". The reached RMS is in brackets where it is more than 5 % off the wanted one. A larger one
favours the rule a little: from 5 to 10 km the fuel falls by 1 to 4 % only on the halo orbits. The model is linear.

## Rules

- *LQ*: periodic linear quadratic regulator with the filter (LQG).
- *Target point*: least squares of the position after 0.35 and 0.7 revolutions with a weight of the correction.
- *Look ahead*: convex programme over ten corrections with the cost `|u| + price |r|²` and the quadratic value after the
  horizon. It plans with the mean only. **It is a predictive controller but neither robust nor stochastic**, so it is no verdict on those.
- *Cancel + side*: Floquet cancellation of the growing mode at each chance, and a part across that the mode does not feel.
- *Band + side*: the band that is optimal without a smallest impulse, with the part across.
- *Impulse + side*: the periodic impulse rule of [PERIODIC_IMPULSE_CONTROL.md](PERIODIC_IMPULSE_CONTROL.md), with the part across as
  a fixed share of the correction.
- *Impulse, priced side*: the same, but the part across is made when it pays for itself. It can also start a correction alone.
- *Impulse, timed side*: the same with a full part across every 1, 2, 4, 7 or 14 chances.
- *Trained*: a linear map and a ball, trained for the cost `|u| + price |r|²` without errors of the engine and
  **without a smallest impulse**.

Fuel in m/s per year at the wanted RMS position error. The standard error is at most 0.006 everywhere, and at most 0.002 for the rules with the least fuel.

### Earth-Moon L2 halo, smallest impulse 1 mm/s

| Rule | 0.5 km | 1 km | 2 km | 3 km | 5 km | 10 km |
| --- | --- | --- | --- | --- | --- | --- |
| LQ | **2.799** | **1.249** | 1.035 | 0.984 | 0.957 | 0.945 |
| Target point | – | – | 1.263 | 1.226 | 1.205 (4.7) | 1.188 |
| Look ahead | – | 1.394 | 1.232 | 1.213 | 1.204 | 1.203 (6.1) |
| Cancel + side | – | 2.324 | 1.266 | 1.230 | 1.215 | 1.206 |
| Band + side | – | – | 1.053 | 0.954 | 0.917 | **0.895** |
| Impulse + side | – | – | 1.051 | 0.953 | 0.918 | 0.896 |
| Impulse, priced side | – | – | 0.975 | 0.922 | **0.902** (4.6) | 0.902 (4.6) |
| Impulse, timed side | – | – | 1.597 (1.5) | 1.597 (1.5) | 1.278 (4.4) | 1.278 (4.4) |
| Trained | – | 1.341 (0.8) | **0.956** | **0.921** (2.8) | 0.905 (4.1) | 0.897 (6.0) |

### Earth-Moon L1 halo, smallest impulse 1 mm/s

| Rule | 0.5 km | 1 km | 2 km | 3 km | 5 km | 10 km |
| --- | --- | --- | --- | --- | --- | --- |
| LQ | **3.282** | 1.636 | 1.492 | 1.461 | 1.444 | 1.433 |
| Target point | – | 1.867 | 1.721 | 1.700 (2.8) | 1.684 | 1.656 |
| Look ahead | – | 1.784 | 1.700 | 1.689 | 1.684 | 1.683 (5.4) |
| Cancel + side | – | 2.790 | 1.725 | 1.703 | 1.690 | 1.681 |
| Band + side | – | – | 1.446 | 1.402 | 1.372 (5.3) | **1.353** (10.7) |
| Impulse + side | – | – | 1.446 | 1.402 | 1.373 (5.3) | 1.354 (10.7) |
| Impulse, priced side | – | – | **1.404** | **1.377** | **1.368** (4.7) | 1.363 |
| Impulse, timed side | – | – | 2.098 (1.5) | 1.844 (2.2) | 1.844 (2.2) | 1.617 (6.1) |
| Trained | – | **1.533** | 1.417 (1.8) | 1.391 (2.5) | 1.380 (3.7) | 1.375 (5.6) |

### Earth-Moon L2, near the Moon, smallest impulse 1 mm/s

| Rule | 0.5 km | 1 km | 2 km | 3 km | 5 km | 10 km |
| --- | --- | --- | --- | --- | --- | --- |
| LQ | **4.573** | **1.236** | 0.747 | 0.599 | 0.493 | **0.414** |
| Target point | – | – | 0.809 | 0.712 (2.7) | 0.725 (4.5) | 0.725 (4.5) |
| Look ahead | – | 1.332 | 0.810 | 0.639 | 0.511 | 0.419 |
| Cancel + side | – | – | 1.462 | 1.256 (2.8) | 1.062 (5.5) | 0.964 (11.2) |
| Impulse, priced side | – | – | 1.171 | 0.757 (2.8) | 0.637 | 0.624 |
| Impulse, timed side | – | – | 1.544 | 1.544 (2.0) | 1.546 | 1.546 (5.0) |
| Trained | – | 1.303 (0.9) | **0.725** (1.8) | **0.571** (2.7) | **0.474** (4.3) | 0.447 (5.8) |

### Earth-Moon L2 halo, smallest impulse 10 mm/s

| Rule | 0.5 km | 1 km | 2 km | 3 km | 5 km | 10 km |
| --- | --- | --- | --- | --- | --- | --- |
| LQ | – | 1.697 | 1.558 (1.3) | 1.558 (1.3) | 1.558 (1.3) | 1.558 (1.3) |
| Target point | – | – | **1.291** | 1.243 | 1.218 | 1.211 |
| Look ahead | – | **1.623** | 1.296 | 1.250 | 1.223 | 1.212 |
| Cancel + side | – | – | 1.804 | 1.326 | 1.254 | 1.229 |
| Band + side | – | – | – | 1.414 | 1.321 | 1.294 (10.7) |
| Impulse + side | – | – | – | 1.291 | 1.182 | 1.143 (11.0) |
| Impulse, priced side | – | – | 1.401 (1.9) | **1.201** | **1.148** | **1.134** |
| Impulse, timed side | – | – | 2.131 (1.9) | 1.938 (2.1) | 1.938 (2.1) | 1.644 (6.3) |
| Trained | – | 1.916 (0.9) | 1.346 | 1.307 (2.8) | 1.288 (4.0) | 1.271 (9.0) |

## Differences with their uncertainty

All ships of all rules share their random numbers, so differences to the LQ rule are paired. The half width is 95 %. The intervals of P95 and P99 come from
order statistics.

| Orbit, smallest impulse | RMS, km | Rule | Less than LQ, m/s per year | P95 | P99 |
| --- | --- | --- | --- | --- | --- |
| Earth-Moon L2 halo, 1 mm/s | 1 | Trained | -0.093 ± 0.002 | 1.417 to 1.430 | 1.443 to 1.493 |
| Earth-Moon L2 halo, 1 mm/s | 2 | Impulse, priced side | +0.059 ± 0.002 | 1.053 to 1.072 | 1.085 to 1.105 |
| Earth-Moon L2 halo, 1 mm/s | 2 | Trained | +0.079 ± 0.002 | 1.028 to 1.044 | 1.060 to 1.086 |
| Earth-Moon L2 halo, 1 mm/s | 3 | Impulse, priced side | +0.062 ± 0.002 | 0.997 to 1.014 | 1.027 to 1.048 |
| Earth-Moon L2 halo, 1 mm/s | 3 | Trained | +0.064 ± 0.002 | 0.998 to 1.007 | 1.021 to 1.043 |
| Earth-Moon L2 halo, 1 mm/s | 5 | Impulse, priced side | +0.055 ± 0.002 | 0.976 to 0.990 | 1.004 to 1.025 |
| Earth-Moon L2 halo, 1 mm/s | 5 | Trained | +0.052 ± 0.002 | 0.983 to 0.996 | 1.010 to 1.023 |
| Earth-Moon L1 halo, 1 mm/s | 1 | Trained | +0.103 ± 0.002 | 1.637 to 1.662 | 1.684 to 1.715 |
| Earth-Moon L1 halo, 1 mm/s | 2 | Impulse, priced side | +0.088 ± 0.002 | 1.512 to 1.527 | 1.550 to 1.584 |
| Earth-Moon L1 halo, 1 mm/s | 2 | Trained | +0.075 ± 0.003 | 1.523 to 1.535 | 1.562 to 1.603 |
| Earth-Moon L1 halo, 1 mm/s | 3 | Impulse, priced side | +0.084 ± 0.002 | 1.482 to 1.495 | 1.517 to 1.557 |
| Earth-Moon L1 halo, 1 mm/s | 3 | Trained | +0.070 ± 0.003 | 1.494 to 1.513 | 1.530 to 1.569 |
| Earth-Moon L1 halo, 1 mm/s | 5 | Impulse, priced side | +0.076 ± 0.002 | 1.471 to 1.485 | 1.508 to 1.544 |
| Earth-Moon L1 halo, 1 mm/s | 5 | Trained | +0.064 ± 0.003 | 1.484 to 1.500 | 1.523 to 1.558 |
| Earth-Moon L2, near the Moon, 1 mm/s | 1 | Trained | -0.068 ± 0.002 | 1.384 to 1.395 | 1.415 to 1.441 |
| Earth-Moon L2, near the Moon, 1 mm/s | 2 | Impulse, priced side | -0.425 ± 0.002 | 1.248 to 1.266 | 1.281 to 1.312 |
| Earth-Moon L2, near the Moon, 1 mm/s | 2 | Trained | +0.022 ± 0.001 | 0.785 to 0.793 | 0.812 to 0.826 |
| Earth-Moon L2, near the Moon, 1 mm/s | 3 | Impulse, priced side | -0.158 ± 0.002 | 0.827 to 0.844 | 0.861 to 0.886 |
| Earth-Moon L2, near the Moon, 1 mm/s | 3 | Trained | +0.028 ± 0.001 | 0.623 to 0.633 | 0.648 to 0.680 |
| Earth-Moon L2, near the Moon, 1 mm/s | 5 | Impulse, priced side | -0.144 ± 0.002 | 0.719 to 0.733 | 0.751 to 0.798 |
| Earth-Moon L2, near the Moon, 1 mm/s | 5 | Trained | +0.019 ± 0.001 | 0.529 to 0.537 | 0.548 to 0.575 |
| Earth-Moon L2 halo, 10 mm/s | 1 | Trained | -0.219 ± 0.005 | 2.028 to 2.047 | 2.078 to 2.119 |
| Earth-Moon L2 halo, 10 mm/s | 2 | Impulse, priced side | +0.156 ± 0.006 | 1.509 to 1.528 | 1.549 to 1.596 |
| Earth-Moon L2 halo, 10 mm/s | 2 | Trained | +0.212 ± 0.005 | 1.442 to 1.469 | 1.481 to 1.513 |
| Earth-Moon L2 halo, 10 mm/s | 3 | Impulse, priced side | +0.357 ± 0.005 | 1.290 to 1.308 | 1.328 to 1.383 |
| Earth-Moon L2 halo, 10 mm/s | 3 | Trained | +0.250 ± 0.005 | 1.407 to 1.418 | 1.439 to 1.481 |
| Earth-Moon L2 halo, 10 mm/s | 5 | Impulse, priced side | +0.410 ± 0.005 | 1.233 to 1.248 | 1.265 to 1.301 |
| Earth-Moon L2 halo, 10 mm/s | 5 | Trained | +0.270 ± 0.005 | 1.380 to 1.399 | 1.421 to 1.449 |

## What follows

1. **Halo orbits, 2 km and more:** the impulse rule with a priced part across needs 5 to 6 % less fuel than the LQ rule at the same accuracy. The trained rule
   is equal to it within 0.02 m/s per year. The two were found in different ways, which suggests that little is left to gain for this class of cost.
2. **Halo orbits, 1 km and less:** the LQ rule is the best, except on L1 at 1 km, where the trained rule needs 6 % less. The rules built around the growing mode do not reach
   1 km, or only at a much higher cost, since accuracy costs more than stability there.
3. **Near the Moon:** the LQ rule wins against all rules built around the growing mode. Only the trained rule is 3 to 5 % better between 2 and 5 km.
   This confirms the earlier warning about free corrections on this orbit.
4. **Smallest impulse of 10 mm/s:** the LQ rule cannot be tuned: a loose LQ rule commands small corrections, which are dropped.
   The table lists its best setting, which reaches 1.3 km at all wanted levels. An LQ rule that adds up the dropped commands until they reach
   10 mm/s was not tried, so the differences to LQ at 10 mm/s measure this choice in part. The impulse rule needs 1.13 to 1.20, which is 3 to 6 % less than the best target point or look ahead rule at 3 km and more.
   At 2 km the target point rule is best, and at 1 km the look ahead rule.
5. **A band that ignores the smallest impulse is worse** than the impulse rule by 9 to 13 % at 10 mm/s and equal to it at 1 mm/s. So in these tests the periodic impulse rule pays only
   where the smallest impulse is larger than the noise of a day.
6. **A side part at set times is bad** (1.28 and more on L2 against 0.90). The part across should be small and frequent.
7. **Escape:** at 5 km and less no ship out of 1000 went farther than 100 km with any rule on the halo orbits, so the probability in 1.5 counted years is below
   0.30 % (one-sided, 95 %). At 10 km some did, for the rules with a small fixed share. In the linear model an escape is only a large excursion. Near the Moon at 10 km RMS the LQ rule had 216 such ships and the look ahead rule 267, so 10 km is not a safe setting there; the trained rule had none at 5.8 km.

## Against the lower bound

For one chance per day the floor of the growing mode is 0.855 (L2) and 1.329 (L1) m/s per year with 1 mm/s, and 1.104 (L2) with 10 mm/s. The best rules at
10 km need 0.895, 1.353 and 1.134. The remaining 2 to 5 % include the errors of the engine, which the floor leaves out.

## Limits and status

**Gate E: partially passed.** Same times, fixes, chances, impulse, errors and seeds; tuning and results are apart; differences are paired. Missing:

- a robust or stochastic predictive controller. The look ahead rule is a certainty-equivalent one;
- a trained rule that knows the smallest impulse;
- the full equations. One orbit was flown in an ephemeris model ([EPHEMERIS_VALIDATION.md](EPHEMERIS_VALIDATION.md));
- the sweep of the LQ rule is a grid of 15 weights with interpolation, and all rules were interpolated the same way.
