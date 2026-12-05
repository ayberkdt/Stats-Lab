# ADR-0176: Gauge and consensus intervals, nested gauge layout and Phase II check-standard charts

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 06 of the measurement roadmap names intervals for variance
components that are not standard Wald intervals, a consensus value whose
between-laboratory variance has an interval and a Bayesian counterpart, the
nested layout beside the crossed one, and the Phase I / Phase II separation
for control charts on check standards. The repository already had balanced
and unbalanced gauge studies with REML and Satterthwaite-type intervals,
Shewhart charts and run rules, the random-effects consensus with four
estimators of `tau^2`, and the CUSUM and EWMA monitors. It had no interval
for `tau^2`, no posterior of the consensus, no modified large-sample or
bootstrap interval for gauge components, no nested layout and no way to fix
limits from Phase I and apply them, or the monitors, to new check-standard
readings.

## Decision

1. **New module `measurement.quality_control.msa_intervals` (layer 5), standard library
   only**, reusing `crossed_gauge_study`, `individuals_chart`,
   `western_electric_signals`, `EwmaMonitor` and `CusumMonitor`:
   - `tau2_q_profile_interval`: the Q-profile interval of `tau^2` from the
     chi-square law of the generalized Cochran statistic, with ends at zero
     when `Q(0)` does not exceed the quantile [EQ-MEAS-ILC-007];
   - `hierarchical_consensus`: the posterior of the consensus value and of
     `tau` for a declared half-Cauchy, half-normal or uniform prior on
     `tau`, the mean integrated out analytically and `tau` on a midpoint
     grid; a prior scale is never defaulted and a grid that cuts off the
     posterior is refused [EQ-MEAS-ILC-008];
   - `mls_interval` and `crossed_mls_intervals`: the modified large-sample
     (Graybill-Wang type) interval of a non-negative combination of mean
     squares, applied to the repeatability, the gauge variance and the total
     variance of the balanced crossed study; combinations with a negative
     coefficient are refused [EQ-MEAS-MSA-011];
   - `crossed_parametric_bootstrap`: percentile intervals of the components,
     the gauge variance and the gauge ratios, drawing the four independent
     scaled chi-square mean squares of the fitted model [EQ-MEAS-MSA-012];
   - `nested_gauge_study`: parts nested in operators, ANOVA components with
     the expected mean squares [EQ-MEAS-MSA-013];
   - `phase_one_check_standard`, `phase_two_shewhart` and
     `check_standard_monitor`: limits estimated in Phase I and held fixed,
     signals in Phase II, and EWMA or CUSUM started from the Phase I mean
     and standard deviation [EQ-MEAS-MSA-014].
2. **The method is part of every result.** Each interval carries its method
   name and notes; negative moment estimates stay raw, the Phase I chart is
   refused when it has signals unless the caller accepts them, and every
   unsupported input raises `ValueError`.
3. **No formula without a derivation.** The Graybill-Wang interval is
   derived here from the chi-square pivots of the mean squares (the paper
   and the monograph of Burdick, Borror and Montgomery were read as
   abstracts only), the Q-profile equation from the law of `Q`, and the
   nested expected mean squares are verified against explicit projection
   matrices.

## Consequences

- Not started: modified large-sample intervals for the single components
  `sigma_O^2`, `sigma_PO^2` and `sigma_P^2` (differences of mean squares)
  and for the ratios (percent contribution, percent study variation, ndc);
  Bayesian intervals and posterior predictive checks for gauge components;
  resampling of experimental units; Kenward-Roger degrees of freedom;
  destructive layouts; intervals for the nested layout; a correlated
  laboratory-effect version of the Q-profile interval and of the
  hierarchical consensus; prior-sensitivity reports beyond calling the
  function with several priors; the average run length of monitors with an
  estimated baseline, the uncertainty of the estimated Phase I center and
  standard deviation, and correction for serial correlation of the baseline.
- The percentile parametric bootstrap under-covers (below), so its intervals
  are reported with their method and are not presented as exact.
- The grid of the hierarchical consensus is a midpoint rule; the tail check
  guards against a grid that is too short, and the uniform prior is a
  stated cut at `tau_max`.

## Verification evidence

`tests/test_measurement_msa_intervals.py` (44 tests), fixture IDs in the
test names:

- FX-06-PT-CONSENSUS: `Q(0) = 57.58350369` (stored 57.58350369), `Q` at the
  ends of the 95 % interval equals the chi-square quantiles 12.8325 and
  0.831212 to 1e-8 (ends 0.0204157 and 0.403080 for `tau^2`), the
  Paule-Mandel value 0.06190607542 gives `Q = 5` to 1e-6 and the
  DerSimonian-Laird 0.04568831717, Paule-Mandel and REML 0.0612155 values
  lie inside. The hierarchical posterior mean 10.2443 with a half-Cauchy
  prior of scale 0.1 equals the mean of a joint `(mu, tau)` grid to 2e-4
  and lies within 0.01 of the fixture means 10.24617279 (Paule-Mandel) and
  10.24341556 (DerSimonian-Laird); doubling the grid changes it by under
  1e-5 relatively.
- FX-06-GRR-BALANCED: repeatability 0.014 and its chi-square interval
  0.00763959 to 0.0335349 on 15 degrees of freedom to 1e-13; the gauge
  variance with the raw interaction 0.0465 (components 0.014, -0.000791667,
  0.03329166667) with interval 0.0209847 to 1.37606, recomputed from the
  mean squares of the fixture to 1e-9; total variance 2.186375; bootstrap
  point estimates 0.04729166667, 2.162234245, 14.70453755 and 9.484643359
  to their stored digits.
- Simulated coverage with binomial MCSE, seeded: Q-profile 0.9525 in 400
  runs (MCSE 0.011); on 300 simulated 5 x 3 x 2 studies the MLS intervals
  covered 0.930 (0.015) for the repeatability, 0.963 (0.011) for the gauge
  variance and 0.963 (0.011) for the total variance, and the percentile
  parametric bootstrap 0.867 (0.020), 0.820 (0.022) and 0.857 (0.020) for
  the repeatability, gauge variance and part variance; the repeatability
  value matches the analytic coverage 0.914 of the percentile interval of a
  chi-square scale within 3.5 MCSE.
- Nested layout (no published fixture; recomputed): sums of squares equal
  `y' A y` of the projection matrices to 1e-10, degrees of freedom equal
  their traces, the expected mean squares equal `tr(A Sigma) / df` to 1e-12
  and the moment estimators return the components from the expected mean
  squares; invariance to the order of operators and parts and to a common
  shift.
- Check standards (closed forms recomputed): limits `mean +- 3 MRbar / d2`
  with `d2(2) = 2 / sqrt(pi)` to 1e-12; the EWMA equals the exponentially
  weighted sum and the CUSUM the suffix-sum form to 1e-10 and 1e-12; a
  one-sigma shift passes the 3-sigma limits but is caught by both monitors.
