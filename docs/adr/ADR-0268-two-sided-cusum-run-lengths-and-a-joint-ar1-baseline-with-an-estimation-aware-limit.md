# ADR-0268: Two-sided CUSUM run lengths and a joint AR(1) baseline estimate with a limit that allows for the estimate

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.quality_control.monitors` has the CUSUM and its Brook-Evans run length, including
a joint chain of the pair of one-sided statistics for the symmetric chart.
`measurement.quality_control.monitor_delay_ar1` and `measurement.quality_control.monitor_steady_ar1` treat the
upper CUSUM under AR(1) readings and a limit designed with an estimated
autocorrelation. Four things were missing: a two-sided chart whose sides have
their own allowance and threshold, or only one side, with the distribution of
the run length; a check of the classical rule that combines the two one-sided
run lengths; a joint estimate of the in-control mean, variance and
autocorrelation from a Phase I record by the exact AR(1) likelihood; and a
Phase II limit that allows for the fact that all three were estimated.

No source was read for this change. The chart statistics are those of
[REF-PAGE-1954] and the cell chain is that of [REF-BROOK-EVANS-1972] as used in
`measurement.quality_control.monitors`. The combination rule of the one-sided run lengths is
classical and was not read. Everything else is derived here and checked by
independent routes in the tests.

## Decision

1. **A new module `measurement.quality_control.monitor_two_sided` (layer 5)**, standard
   library only, using `uncertis.numerics.linalg` and `measurement.quality_control.monitors`. It changes
   no existing module. Public names, exported from `uncertis.measurement`:
   - `cusum_two_sided_arl` and `cusum_signal_probabilities`: the joint
     Brook-Evans chain of `(C+, C-)` with separate allowances and thresholds,
     either side switchable off, the run length and `P(RL <= t)`
     [EQ-MEAS-QC-070];
   - `combine_one_sided_arls` and `cusum_two_sided_arl_combined`: the
     combination rule `1 / ARL = 1 / ARL_upper + 1 / ARL_lower`
     [EQ-MEAS-QC-071];
   - `cusum_lattice_arl` and `cusum_lattice_signal_probabilities`: the exact
     chain for integer readings in rational arithmetic [EQ-MEAS-QC-072].
2. **A new module `measurement.quality_control.monitor_baseline_ar1` (layer 5)**, standard
   library only, using `uncertis.numerics.linalg`, `core.random_streams` and
   `measurement.quality_control.monitors`:
   - `ar1_log_likelihood`, `ar1_score`, `ar1_simulate`: the exact Gaussian
     likelihood of a stationary AR(1) record, its analytic score and a
     sampler [EQ-MEAS-QC-073];
   - `fit_ar1`, `Ar1Fit` and `ar1_observed_information`: the joint estimate
     of mean, marginal variance and coefficient with standard errors from the
     observed information [EQ-MEAS-QC-074];
   - `cusum_peak`, `known_parameter_cusum_limit` and `known_limit_table`: the
     peak identity of the false-alarm probability within a horizon and the
     known-parameter limit as a simulated quantile [EQ-MEAS-QC-075];
   - `bootstrap_limit_multiplier`, `cusum_limit_curve`, `CusumLimitCurve`,
     `estimated_baseline_chart`, `EstimatedBaselineChart` and
     `estimated_baseline_false_alarm_study` with `EstimatedBaselineStudy`: the
     limit rule `h = lambda H(phi_hat)` with a bootstrap multiplier and the
     seeded unconditional false-alarm study [EQ-MEAS-QC-076].
3. **The readings of the two-sided chain are independent.** The two-sided
   CUSUM under AR(1) readings needs a joint grid with the last reading and is
   not provided; the AR(1) baseline module uses simulation for the Phase II
   chart.
4. **The false-alarm criterion is a probability within a horizon**, not an
   average run length, because the run length averaged over estimated
   baselines is dominated by short baselines that give very short runs.
5. **The corrected limit is a rule, not a number**: the multiplier is
   calibrated on the whole procedure (estimate, limit rule, Phase II chart) in
   bootstrap worlds. By location and scale invariance it depends on the
   record only through its length and the fitted coefficient, so it is
   tabulated on a grid and interpolated.

## Consequences

- The joint chain costs `O(n^6)` dense work in pure Python for `n` cells per
  statistic; 16 cells take about half a second and the default is 12.
- The combination rule was exact in most cases tried and wrong by up to 6.7
  percent in a seeded sweep when one threshold is small. This ADR does not
  prove when it is exact; the function is documented as a checked
  approximation.
- The calibration is first order in `1 / n`. At 40 baseline readings the
  corrected limit still leaves a false-alarm probability of 0.1365 against a
  target of 0.1 (the plug-in limit leaves 0.4205); at 200 readings it is
  within the Monte Carlo error of the target.
- The limits come from simulation: the known-parameter limit carries a
  quantile noise of about `sqrt(alpha (1 - alpha) / n_paths)` in the
  probability it achieves, and the same holds for the multiplier. Seeds are
  explicit and every result is reproducible.
- A baseline for which the likelihood has no maximum with `|phi| < 0.999`
  raises an error in `fit_ar1`; inside the bootstrap such a world is replaced
  by a fresh one.
- A Phase I record with a trend, a change point or non-Gaussian errors is
  outside the model; the estimate is not robust to it.
- The EWMA is not covered by the new limit rule.

## Verification evidence

`tests/test_measurement_monitor_two_sided.py` (24 tests) and
`tests/test_measurement_monitor_baseline_ar1.py` (18 tests). No roadmap
fixture covers this package, so no `FX-` identifier is used; the oracles are
named in the test modules.

- Lattice chain against an exhaustive walk over all paths in exact
  arithmetic: `P(RL <= t)` for `t = 1..9` of the three-point law (`3^9`
  paths) and `1..7` of the five-point law (`5^7` paths), symmetric and
  asymmetric charts and each side alone, equal as fractions. Closed forms:
  `h (h + 1)` for the reflected symmetric walk (`h = 2, 3, 5, 8`), run lengths
  2, 4 and 5 for `h = 1`. The rational run length equals a float propagation
  of the tail sum to 1e-12 in three charts.
- Joint chain against the library: symmetric two-sided chain (58.316063197076
  at `n = 10`) and one-sided chains to 1e-12; a lower-only chart at shift `d`
  equals the upper one at `-d`; an unreachable second side (allowance 1e6)
  equals the one-sided chain to 1e-12; steps between 6, 10, 14 and 18 cells
  (57.3941, 58.3161, 58.5578, 58.6547) shrink; the tail sum of `P(RL > t)`
  equals the linear solve to 1e-9. Seeded runs of the library monitor: 59.938
  (error 1.318) against 58.615 at no shift, 6.3595 (error 0.0861) against
  6.4083 at shift 1, and for an asymmetric chart 18.875 (error 0.2918)
  against 19.063; the share signalling by reading 30 is 0.8193 (error 0.0070)
  against 0.8168.
- Combination rule: equal as fractions in five lattice cases (345 and 690 for
  the five-point law at `k = 1`, `h = 3`), equal to 7.4e-14 relative on the
  cell chain with equal cell counts, off by 0.87 percent for thresholds 0.8
  and 2.0, and in a seeded sweep of 400 random lattice charts exact in 199 and
  wrong in 40 (largest error 6.7 percent, all with a threshold of at most 3).
- AR(1) likelihood: dense Cholesky route to a relative 1.4e-15 at three
  parameter sets for 12 readings; analytic score against central differences
  to 1.1e-10 relative.
- Joint estimate: a 15-reading record from `(10, 4, 0.5)` gives
  `(9.700558, 4.700229, 0.586065)`; the dense profile on 496 values of `phi`
  peaks within 6.5e-5 and the estimate's likelihood is 5.8e-8 above the grid
  maximum; the score at the estimate of a 60-reading record is below 4.3e-16
  of its scale and 124 local neighbours have lower likelihood; location and
  scale equivariance to 4e-15; the mean reported standard errors are 0.949,
  1.043 and 1.008 times the spread of 600 estimates from records of 200
  readings.
- Peak identity: a chart with limit `h` signals within a path exactly when
  the peak reaches `h`, on 200 random paths against the library monitor. For
  independent readings the simulated limit 5.1177 (8000 paths, `k = 0.5`,
  `T = 60`, `alpha = 0.1`) has false-alarm probability 0.1021 from the
  two-sided chain.
- Multipliers (800 worlds, fitted `phi = 0.5`): 2.43, 1.38 and 1.07 at 40,
  120 and 500 baseline readings.
- Unconditional false-alarm study (true `(10, 4, 0.5)`, `k = 0.5`, `T = 100`,
  `alpha = 0.1`): 40 baseline readings, 2000 replications: known 0.0875,
  plug-in 0.4205, corrected 0.1365; 200 readings, 1500 replications: known
  0.1200, plug-in 0.1967, corrected 0.0927.
