# ADR-0310: EWMA limit for readings standardized by an estimated AR(1) baseline

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.monitor_ewma_baseline` gives the EWMA limit for a baseline whose
mean and scale are estimated from `m` independent readings, and
`measurement.monitor_baseline_ar1` estimates a stationary AR(1) baseline
jointly (mean, marginal variance, coefficient) and designs a CUSUM limit with
a parametric-bootstrap multiplier. The EWMA chart with an estimated
autocorrelation in its limit was open.

No source was read for this change. Every formula is derived here and checked
by an independent route in the tests. The chart is that of Roberts (cited as
`REF-ROBERTS-1959`, already in the references); the Brook-Evans chain, the
Nystroem run length of `measurement.monitor_delay_ar1` and `EwmaMonitor` are
existing code used only as oracles.

## Decision

1. **New module `measurement.monitor_ewma_baseline_ar1` (layer 5)**, standard
   library only. It changes no existing module and reuses the fit, the
   simulator and the tabulation helpers of `measurement.monitor_baseline_ar1`
   and the chart `measurement.monitors.EwmaMonitor`:
   - `ewma_ar1_variance`: the variance of the EWMA statistic of a
     unit-variance stationary AR(1) process at a finite number of readings
     (recursion) and its limit in closed form [EQ-MEAS-QC-090];
   - `ewma_peak`, `known_parameter_ewma_limit`, `known_ewma_limit_table`,
     `ewma_false_alarm_probability`, `ewma_run_length_study` and
     `EwmaRunLengthStudy`: the signalling rule as the peak of `|y_t|`, the
     known-parameter limit as a simulated quantile of the peak, and the
     simulated probability within a horizon and run length with standard
     errors [EQ-MEAS-QC-091];
   - `ewma_bootstrap_limit_multiplier`, `ewma_limit_curve`, `EwmaLimitCurve`,
     `estimated_ewma_chart`, `EstimatedEwmaChart`,
     `estimated_ewma_false_alarm_study` and `EstimatedEwmaStudy`: the limit
     `h = lambda_m H(phi_hat)` with a parametric-bootstrap multiplier of the
     whole procedure, the route of the CUSUM module [EQ-MEAS-QC-092];
   - `ewma_direct_limit`: the constant limit calibrated directly at a given
     true coefficient, a benchmark [EQ-MEAS-QC-093].
2. **Bootstrap multiplier, not a direct calibration, is the rule.** The limit
   has to depend on the estimate, and a direct calibration needs the unknown
   true coefficient; the multiplier is tabulated against `phi` because by
   location and scale invariance it depends on the data only through `m` and
   `phi_hat`. The direct calibration is kept as a benchmark and for the trend
   in `m`.
3. **Limits are simulated with fixed seeds, not exact.** The in-control
   false-alarm probability within a horizon has no closed form under AR(1)
   readings; the module reports Monte Carlo standard errors and does not
   claim an exact calibration.

## Consequences

- The multiplier calibrates the false-alarm probability averaged over Phase I
  records of the fitted model to first order in `1 / m`. It is not a
  guarantee for one record, and at short records a remainder is left
  (see below); it also carries Monte Carlo noise of the order
  `sqrt(alpha (1 - alpha) / n_boot)` in the probability it achieves.
- A mean shift, a detection delay with the estimated baseline, an upper
  one-sided EWMA, a sequence of Phase I updates and higher-order AR models are
  not provided. The existing `measurement.monitor_steady_ar1` treats the
  estimated coefficient alone through its asymptotic normal law with the mean
  and scale known; it was not changed and not compared.

## Verification evidence

`tests/test_measurement_monitor_ewma_baseline_ar1.py`, no roadmap fixture (the
oracles carry `ORACLE-` names), `lambda = 0.2`:

- Variance of the statistic: the recursion equals the double sum and a
  covariance recursion of the state `(y_t, z_t)` at 1e-12 relative for
  `lambda` in 0.05 to 1, `phi` in -0.7 to 0.9 and `t` in 1 to 60, the limit
  formula equals the recursion at `t = 3000` at 1e-12 (`V = 0.259259` for
  `phi = 0.5`), and the simulated variances of `y_5` and `y_80` of 6000
  seeded paths are within four standard errors (standardized differences
  0.64 and -1.15).
- Known parameters: the peak equals the largest `|value|` held by
  `EwmaMonitor` and the monitor signals within a path exactly when the peak
  reaches its limit (200 seeded paths); at `phi = 0` the probability at the
  simulated limit for `T = 60` is 0.0486 by an independent chain against
  `alpha = 0.05`, the simulated probability at `h = 1` is 0.0959 (standard
  error 0.0033) against the chain 0.0962; the mean run length at `L = 2` is
  45.02 (standard error 0.77) against `ewma_arl` 44.52, and 99.65 (1.73)
  against 100 at the width of `ewma_width_for_arl`; at `phi = 0.5` it is
  17.88 (0.30) against `ewma_arl_ar1` 17.74.
- Estimated baseline, `phi = 0.5`, `T = 100`, `alpha = 0.05`: the direct
  limit is 2.61, 1.97 and 1.79 for `m` = 20, 60 and 150 against the known
  limit 1.66 and holds the averaged rate at 0.046 (standard error 0.006) for
  `m = 60`; the multiplier at the true `phi` is 1.567, 1.176 and 1.063 for
  `m` = 30, 100 and 250; the averaged false-alarm rate with the plug-in limit
  is 0.135 and with the corrected limit 0.065 at `m = 100` (1500
  replications, standard errors 0.009 and 0.006), and 0.350 and 0.128 at
  `m = 30`, so the corrected limit at `m = 30` still exceeds `alpha`.
