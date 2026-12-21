# Comparison with other rules

> **Correction, 21 December 2026.** This report used to call its densest chances "hourly". They were
> every 1/300 of a revolution: 1.19 h on the L2 halo, 0.95 h on the L1 halo and 0.52 h near the Moon.
> The labels are corrected; the numbers are unchanged. The noise of the measurements was given per
> hour, as a spectral density, so all orbits had the same information per hour. The weights of the
> regulator ended at 1000, where its fuel still falls. The comparison with equal chances, errors of
> execution, a smallest impulse and wider sweeps is [FAIR_BASELINE_COMPARISON.md](FAIR_BASELINE_COMPARISON.md),
> and **its conclusions replace those below** where they differ.

![Fuel against position error](figures/fuel_accuracy.png)

*Fuel against position error for a year. (a) With a chance at every step the band with a part across the
correction needs less fuel than the regulator at the same error, down to about 1.5 km. (b) Near
the Moon the same rule drifts along the orbit and is useless; the regulator is the better choice.
Points are settings, not fitted curves; the axes of the panels differ. 200 ships per point.*

## Method

Linear model with all six coordinates about the orbit, filter of ADR-0609, 200 ships for a year,
at least 12 revolutions; the first quarter is not counted. All rules see the same random numbers.
Settings were swept with seed 1 and the table is from seed 2. Position errors include the error of
the estimate, at least 0.3 km. No ship was dropped. `R` is the weight of the squared correction in
the quadratic cost, in the units of the three-body problem.

- *Band with part across*: the band of ADR-0609 in the best direction. To each correction comes a
  part at a right angle to the growing mode, at most `θ` times as large, along the steepest fall of
  a quadratic cost. By Theorem 8 the ceiling rises by `√(1 + θ²)` at most.
- *LQR*: periodic quadratic regulator of all six coordinates with the filter, so an LQG controller.
- *Target point*: weighs a correction against the position errors after 0.35 and 0.7 periods.
- *Look ahead*: model predictive control, least sum of absolute components over 1.5 revolutions
  with a limit of each coordinate, solved anew at each chance.

## Results

### Earth-Moon L2 halo

| Rule | Setting | Fuel, m/s per year | P95 | P99 | RMS, km | RMS in the last revolution | RMS across the orbit | Corrections per year |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Band of ADR-0609 | every step | 0.749 ± 0.004 | 0.853 | 0.882 | 18.52 | 28.47 | 14.06 | 1363 |
| Band of ADR-0608, one size | every step | 0.754 ± 0.004 | 0.849 | 0.890 | 18.32 | 28.19 | 13.67 | 1370 |
| Floquet cancellation | every step | 4.212 ± 0.003 | 4.283 | 4.303 | 13.71 | 21.35 | 10.44 | 7390 |
| Band with part across | every step, θ = 0.2 | 0.764 ± 0.004 | 0.870 | 0.899 | 7.29 | 9.32 | 4.97 | 1363 |
| Band with part across | every step, θ = 0.4 | 0.807 ± 0.005 | 0.918 | 0.950 | 3.07 | 2.91 | 2.04 | 1363 |
| Band with part across | every step, θ = 0.8 | 0.951 ± 0.005 | 1.085 | 1.122 | 1.64 | 1.60 | 1.17 | 1363 |
| LQR | every step, R = 1000 | 0.946 ± 0.004 | 1.045 | 1.085 | 3.16 | 3.11 | 2.11 | 7390 |
| LQR | every step, R = 100 | 0.999 ± 0.004 | 1.090 | 1.127 | 1.84 | 1.85 | 1.28 | 7390 |
| LQR | every step, R = 10 | 1.136 ± 0.004 | 1.216 | 1.252 | 1.05 | 1.06 | 0.78 | 7390 |
| LQR | every step, R = 1 | 1.446 ± 0.003 | 1.522 | 1.535 | 0.65 | 0.66 | 0.53 | 7390 |
| Correction to zero | 8 per revolution | 1.132 ± 0.005 | 1.250 | 1.299 | 19.49 | 29.84 | 14.74 | 196 |
| Same with part across | 8 per revolution, θ = 0.8 | 1.403 ± 0.006 | 1.546 | 1.601 | 1.52 | 1.53 | 1.09 | 196 |
| LQR | 8 per revolution, R = 100 | 1.060 ± 0.005 | 1.189 | 1.249 | 4.98 | 4.98 | 3.11 | 196 |
| LQR | 8 per revolution, R = 10 | 1.095 ± 0.005 | 1.221 | 1.277 | 2.92 | 2.93 | 1.92 | 196 |
| LQR | 8 per revolution, R = 1 | 1.183 ± 0.005 | 1.302 | 1.367 | 1.71 | 1.73 | 1.19 | 196 |
| Target point | 8 per revolution, R = 10 | 1.159 ± 0.005 | 1.285 | 1.330 | 5.23 | 5.27 | 3.23 | 196 |
| Target point | 8 per revolution, R = 1 | 1.265 ± 0.005 | 1.383 | 1.427 | 1.79 | 1.81 | 1.23 | 196 |
| Target point | 8 per revolution, R = 0.1 | 1.465 ± 0.005 | 1.590 | 1.637 | 1.25 | 1.29 | 0.90 | 196 |
| Correction to zero | 4 per revolution | 1.486 ± 0.009 | 1.689 | 1.770 | 34.34 | 51.72 | 26.01 | 98 |
| Same with part across | 4 per revolution, θ = 0.8 | 1.830 ± 0.011 | 2.081 | 2.203 | 3.52 | 3.52 | 2.43 | 98 |
| LQR | 4 per revolution, R = 100 | 1.501 ± 0.009 | 1.704 | 1.811 | 8.87 | 8.86 | 5.09 | 98 |
| LQR | 4 per revolution, R = 10 | 1.541 ± 0.009 | 1.751 | 1.848 | 5.26 | 5.29 | 3.21 | 98 |
| LQR | 4 per revolution, R = 1 | 1.644 ± 0.009 | 1.866 | 1.947 | 3.09 | 3.19 | 1.99 | 98 |
| Target point | 4 per revolution, R = 10 | 1.538 ± 0.010 | 1.743 | 1.883 | 13.70 | 13.92 | 7.73 | 98 |
| Target point | 4 per revolution, R = 1 | 1.644 ± 0.010 | 1.858 | 1.983 | 3.97 | 4.04 | 2.46 | 98 |
| Target point | 4 per revolution, R = 0.1 | 1.869 ± 0.010 | 2.125 | 2.253 | 2.16 | 2.24 | 1.46 | 98 |

### Earth-Moon L1 halo

| Rule | Setting | Fuel, m/s per year | P95 | P99 | RMS, km | RMS in the last revolution | RMS across the orbit | Corrections per year |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Band of ADR-0609 | every step | 1.108 ± 0.005 | 1.239 | 1.288 | 13.67 | 17.10 | 9.48 | 1763 |
| Band of ADR-0608, one size | every step | 1.110 ± 0.005 | 1.230 | 1.287 | 13.56 | 17.08 | 9.35 | 1763 |
| Floquet cancellation | every step | 5.968 ± 0.004 | 6.060 | 6.107 | 9.85 | 12.69 | 6.59 | 9187 |
| Band with part across | every step, θ = 0.2 | 1.130 ± 0.005 | 1.264 | 1.314 | 3.84 | 3.87 | 2.38 | 1763 |
| Band with part across | every step, θ = 0.4 | 1.193 ± 0.006 | 1.334 | 1.387 | 1.65 | 1.63 | 1.12 | 1763 |
| Band with part across | every step, θ = 0.8 | 1.396 ± 0.006 | 1.557 | 1.609 | 1.08 | 1.09 | 0.79 | 1763 |
| LQR | every step, R = 1000 | 1.370 ± 0.005 | 1.488 | 1.530 | 2.68 | 2.52 | 1.78 | 9187 |
| LQR | every step, R = 100 | 1.408 ± 0.005 | 1.526 | 1.565 | 1.60 | 1.50 | 1.11 | 9187 |
| LQR | every step, R = 10 | 1.504 ± 0.005 | 1.617 | 1.650 | 0.96 | 0.92 | 0.72 | 9187 |
| LQR | every step, R = 1 | 1.753 ± 0.004 | 1.854 | 1.886 | 0.63 | 0.62 | 0.51 | 9187 |
| Correction to zero | 8 per revolution | 1.681 ± 0.006 | 1.833 | 1.864 | 14.87 | 18.96 | 10.40 | 244 |
| Same with part across | 8 per revolution, θ = 0.8 | 2.062 ± 0.008 | 2.239 | 2.284 | 1.09 | 1.09 | 0.80 | 244 |
| LQR | 8 per revolution, R = 100 | 1.576 ± 0.007 | 1.741 | 1.779 | 4.38 | 4.36 | 2.74 | 244 |
| LQR | 8 per revolution, R = 10 | 1.603 ± 0.007 | 1.763 | 1.801 | 2.53 | 2.43 | 1.68 | 244 |
| LQR | 8 per revolution, R = 1 | 1.668 ± 0.007 | 1.823 | 1.870 | 1.51 | 1.44 | 1.07 | 244 |
| Target point | 8 per revolution, R = 10 | 1.698 ± 0.006 | 1.849 | 1.884 | 5.07 | 5.22 | 3.18 | 244 |
| Target point | 8 per revolution, R = 1 | 1.780 ± 0.006 | 1.929 | 1.945 | 1.51 | 1.44 | 1.06 | 244 |
| Target point | 8 per revolution, R = 0.1 | 1.979 ± 0.006 | 2.126 | 2.150 | 0.97 | 0.96 | 0.74 | 244 |
| Correction to zero | 4 per revolution | 2.352 ± 0.013 | 2.653 | 2.758 | 29.28 | 35.65 | 20.79 | 122 |
| Same with part across | 4 per revolution, θ = 0.8 | 2.873 ± 0.016 | 3.262 | 3.401 | 2.58 | 2.57 | 1.81 | 122 |
| LQR | 4 per revolution, R = 100 | 2.359 ± 0.013 | 2.665 | 2.735 | 8.57 | 8.30 | 5.07 | 122 |
| LQR | 4 per revolution, R = 10 | 2.395 ± 0.013 | 2.704 | 2.770 | 4.79 | 4.55 | 2.96 | 122 |
| LQR | 4 per revolution, R = 1 | 2.476 ± 0.014 | 2.790 | 2.844 | 2.83 | 2.71 | 1.89 | 122 |
| Target point | 4 per revolution, R = 10 | 2.387 ± 0.014 | 2.703 | 2.901 | 14.14 | 14.30 | 8.51 | 122 |
| Target point | 4 per revolution, R = 1 | 2.479 ± 0.013 | 2.771 | 2.937 | 3.65 | 3.49 | 2.36 | 122 |
| Target point | 4 per revolution, R = 0.1 | 2.707 ± 0.014 | 3.044 | 3.181 | 1.76 | 1.70 | 1.31 | 122 |

### Earth-Moon L2, near the Moon

| Rule | Setting | Fuel, m/s per year | P95 | P99 | RMS, km | RMS in the last revolution | RMS across the orbit | Corrections per year |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Band of ADR-0609 | every step | 0.137 ± 0.002 | 0.177 | 0.186 | 2269.20 | 3923.77 | 26.62 | 376 |
| Band of ADR-0608, one size | every step | 0.235 ± 0.002 | 0.290 | 0.311 | 1010.05 | 1724.28 | 12.49 | 1053 |
| Floquet cancellation | every step | 3.530 ± 0.002 | 3.574 | 3.588 | 869.24 | 1488.64 | 11.11 | 16697 |
| Band with part across | every step, θ = 0.2 | 0.140 ± 0.002 | 0.180 | 0.189 | 2216.68 | 3822.15 | 26.23 | 376 |
| Band with part across | every step, θ = 0.4 | 0.148 ± 0.002 | 0.190 | 0.200 | 2165.65 | 3723.75 | 25.86 | 376 |
| Band with part across | every step, θ = 0.8 | 0.176 ± 0.002 | 0.226 | 0.238 | 2067.86 | 3535.97 | 25.18 | 376 |
| LQR | every step, R = 1000 | 0.485 ± 0.003 | 0.547 | 0.567 | 4.64 | 4.49 | 2.31 | 16697 |
| LQR | every step, R = 100 | 0.709 ± 0.003 | 0.766 | 0.820 | 2.27 | 2.27 | 1.25 | 16697 |
| LQR | every step, R = 10 | 1.108 ± 0.003 | 1.183 | 1.212 | 1.11 | 1.15 | 0.73 | 16697 |
| LQR | every step, R = 1 | 1.740 ± 0.004 | 1.827 | 1.861 | 0.65 | 0.66 | 0.47 | 16697 |
| Correction to zero | 8 per revolution | 0.656 ± 0.002 | 0.705 | 0.718 | 1046.18 | 1788.76 | 12.83 | 444 |
| Same with part across | 8 per revolution, θ = 0.8 | 0.837 ± 0.003 | 0.903 | 0.918 | 65.32 | 92.75 | 5.28 | 444 |
| LQR | 8 per revolution, R = 100 | 0.415 ± 0.003 | 0.478 | 0.502 | 5.88 | 5.78 | 2.59 | 444 |
| LQR | 8 per revolution, R = 10 | 0.565 ± 0.003 | 0.630 | 0.657 | 3.06 | 3.03 | 1.64 | 444 |
| LQR | 8 per revolution, R = 1 | 0.845 ± 0.003 | 0.914 | 0.951 | 1.55 | 1.57 | 1.02 | 444 |
| Target point | 8 per revolution, R = 10 | 0.640 ± 0.003 | 0.719 | 0.745 | 3.08 | 3.07 | 2.04 | 444 |
| Target point | 8 per revolution, R = 1 | 1.097 ± 0.003 | 1.173 | 1.202 | 1.32 | 1.34 | 0.91 | 444 |
| Target point | 8 per revolution, R = 0.1 | 1.628 ± 0.004 | 1.714 | 1.744 | 1.05 | 1.07 | 0.72 | 444 |
| Correction to zero | 4 per revolution | 0.455 ± 0.002 | 0.507 | 0.518 | 1260.74 | 2152.06 | 15.22 | 222 |
| Same with part across | 4 per revolution, θ = 0.8 | 0.582 ± 0.003 | 0.650 | 0.663 | 421.21 | 606.68 | 9.94 | 222 |
| LQR | 4 per revolution, R = 100 | 0.363 ± 0.003 | 0.424 | 0.448 | 7.78 | 7.66 | 3.33 | 222 |
| LQR | 4 per revolution, R = 10 | 0.499 ± 0.003 | 0.571 | 0.592 | 4.14 | 4.05 | 2.08 | 222 |
| LQR | 4 per revolution, R = 1 | 0.746 ± 0.003 | 0.827 | 0.855 | 2.12 | 2.12 | 1.34 | 222 |
| Target point | 4 per revolution, R = 10 | 0.706 ± 0.009 | 0.911 | 1.011 | 7.38 | 7.34 | 6.21 | 222 |
| Target point | 4 per revolution, R = 1 | 0.813 ± 0.003 | 0.896 | 0.928 | 2.02 | 2.03 | 1.27 | 222 |
| Target point | 4 per revolution, R = 0.1 | 1.321 ± 0.005 | 1.436 | 1.470 | 1.41 | 1.44 | 0.97 | 222 |

### Look-ahead rule, 8 chances per revolution, 20 ships

| Orbit | Rule | Limit in km or θ | Fuel | RMS, km |
| --- | --- | --- | --- | --- |
| Earth-Moon L2 halo | look ahead | 5 | 1.368 ± 0.015 | 5.3 |
| Earth-Moon L2 halo | look ahead | 10 | 1.386 ± 0.016 | 9.1 |
| Earth-Moon L2 halo | look ahead | 20 | 1.396 ± 0.016 | 15.4 |
| Earth-Moon L1 halo | look ahead | 5 | 1.902 ± 0.025 | 5.8 |
| Earth-Moon L1 halo | look ahead | 10 | 1.908 ± 0.024 | 7.9 |
| Earth-Moon L1 halo | look ahead | 20 | 1.909 ± 0.024 | 9.7 |
| Earth-Moon L2 halo | band | 1 | 1.261 ± 0.023 | 26.5 |
| Earth-Moon L2 halo | side | 0.2 | 1.176 ± 0.013 | 5.4 |
| Earth-Moon L2 halo | side | 0.8 | 1.432 ± 0.016 | 1.5 |
| Earth-Moon L1 halo | band | 1 | 1.935 ± 0.029 | 18.3 |
| Earth-Moon L1 halo | side | 0.2 | 1.724 ± 0.022 | 3.0 |
| Earth-Moon L1 halo | side | 0.8 | 2.078 ± 0.025 | 1.1 |

### Full equations of the three-body problem, 40 ships

`value` is `θ` or `R`; the error is that of size and direction of each correction.

| Orbit | Rule | value | Error of execution | Lost | Fuel | RMS in the last revolution, km |
| --- | --- | --- | --- | --- | --- | --- |
| Earth-Moon L2 halo | band | 0 | 0 % | 0 | 0.757 ± 0.010 | 19.4 |
| Earth-Moon L2 halo | side | 0.4 | 0 % | 0 | 0.814 ± 0.010 | 2.4 |
| Earth-Moon L2 halo | side | 0.4 | 3 % | 0 | 0.815 ± 0.010 | 2.4 |
| Earth-Moon L2 halo | quadratic | 100 | 0 % | 0 | 0.990 ± 0.009 | 1.7 |
| Earth-Moon L1 halo | band | 0 | 0 % | 0 | 1.124 ± 0.013 | 12.2 |
| Earth-Moon L1 halo | side | 0.4 | 0 % | 0 | 1.210 ± 0.014 | 1.3 |
| Earth-Moon L1 halo | side | 0.4 | 3 % | 0 | 1.211 ± 0.014 | 1.3 |
| Earth-Moon L1 halo | quadratic | 100 | 0 % | 0 | 1.404 ± 0.011 | 1.4 |

## What follows

- **A chance at every step, halo orbits.** At equal position error the band with a part across needs 15 %
  less fuel than the regulator at about 3 km (L2) or 1.7 km (L1), and 6 to 7 % less at 1.1 to
  1.6 km, with a fifth of the corrections. Below about 1 km the regulator is better.
- **Four or eight chances per revolution.** The regulator is better by 7 to 16 % at the same
  error. The band is derived for corrections at any time and loses its advantage.
- **Near the Moon.** The regulator wins at every useful accuracy. Free corrections change the
  energy, and the drift along the orbit reaches thousands of kilometres in the linear model.
- **Look ahead.** This version needs more fuel than correcting to zero with a small part across.
  It plans as if no more errors came. A version with tightened limits was not tried, so this is no
  verdict on predictive control.
- The floor of the growing mode is only reached by rules that let the other coordinates wander.

## Not done

Sun-Earth orbits in this comparison, tuning beyond the listed settings, a robust predictive
controller, and a fixed probability of escape as a common condition.
