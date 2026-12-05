# ADR-0217: Bayesian gauge intervals, parts as resampling units and run lengths with an estimated baseline

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

Work package 06 of the measurement roadmap has moment, chi-square and
parametric-bootstrap intervals for the gauge study (`measurement.quality_control.msa`,
`measurement.quality_control.unbalanced_studies`, `measurement.quality_control.msa_intervals`). Three items were still
open: credible intervals for the variance components that need no truncation
of negative moments, a bootstrap that resamples the parts (the units that
carry the dependence of the readings) instead of the fitted model, and the
run length of a control chart whose centre and standard deviation are
themselves estimated from a finite reference sample.

## Decision

1. **New module `measurement.quality_control.msa_bayes_arl` (layer 5)**, standard library
   only. It imports `measurement.quality_control.msa`, `measurement.quality_control.unbalanced_studies` (the
   Gauss-Legendre rule) and `measurement.quality_control.msa_intervals` (the interval record)
   and edits none of them.
2. **Bayesian variance components** [EQ-MEAS-MSA-024].
   `gibbs_variance_components` samples the balanced one-way and two-way
   crossed random models with inverse-gamma priors on every variance and a
   flat or normal prior on the mean. The random effects stay in the state, so
   every full conditional is normal or inverse gamma; `full_conditional_laws`
   states them and `log_joint_density` is the density they normalise.
   Intervals are equal-tailed; the gauge ratios are functionals of the sampled
   variances, so no component is truncated. The default prior `IG(1, 0.01)`
   has the squared units of the readings and must be set by the user.
3. **Unit-level resampling** [EQ-MEAS-MSA-025]. `crossed_cluster_bootstrap`
   redraws whole parts with replacement and computes the components and gauge
   ratios of the resampled array (percentile intervals). The operators stay
   the study's operators. `resample="readings"` redraws the readings inside
   the part-operator cells and is the labelled comparison, not a method.
4. **Run lengths with an estimated baseline** [EQ-MEAS-MSA-026].
   `shewhart_conditional_arl` gives `1 / p` given the estimates;
   `ewma_conditional_arl` solves the integral equation of the EWMA by the
   Nystrom method. `shewhart_arl_estimated` and `ewma_arl_estimated` average
   them over the normal law of the estimated centre and the chi-square law of
   the variance estimate by composite Gauss-Legendre integration at two
   refinements (the relative change is returned) and report
   `finite_expectation`, a tail condition for a finite average.
5. **Not decided here:** convergence diagnostics for the sampler (effective
   sample size, several chains), half-Cauchy or other priors on the standard
   deviations, unbalanced layouts, resampling of operators or of both
   factors, bias-corrected bootstrap intervals, a CUSUM chart with an
   estimated baseline, serial correlation of the readings, and non-normal
   readings.

## Consequences

- The credible intervals are those of the declared prior. Averaged over the
  prior they have the nominal coverage (a property of a correct sampler); at
  a fixed truth the between-variance interval of ten groups of three
  readings covered 0.8625 (MCSE 0.039, 80 sets), so a coverage statement
  needs the prior and the design.
- The part bootstrap describes the sampling variability of the parts for the
  operators of the study. At 20 parts its percentile intervals covered 0.883
  for the part variance, below nominal. The reading-level comparison covered
  0.083 for the same quantity.
- The average run length of a chart with estimated limits is not monotone in
  the estimation effort: for ten subgroups of five it is below the
  known-parameter value at `L = 2` and above it at `L = 3`. It is infinite
  unless the tail condition holds; the value returned in that case depends on
  the truncation of the integral and is flagged.
- The EWMA average costs a few seconds with the default settings (one
  integral equation per quadrature point). The finiteness condition for the
  EWMA chart is a large-deviation approximation, used as a flag.

## Verification evidence

`tests/test_measurement_msa_bayes_arl.py` (27 tests). Fixture
FX-06-GRR-BALANCED supplies the study (stored components 0.014,
-0.0007916666667, 0.03329166667 and 2.139875 within half a unit of the last
digit; the resampling kernel equals `crossed_gauge_study` at 1e-12 and equals
the ANOVA of an explicitly duplicated array). No other roadmap fixture exists
for these results; the other expected values are brute-force normalisations,
closed forms, enumeration or seeded simulation inside a stated number of
standard errors:

- every full conditional (the mean, one effect of each of the three factors
  and the four variances) against grid normalisation of the log joint:
  moments agree to 1e-9 (mean) and 1e-7 (variance), and the variance
  conditionals differ from the stated inverse-gamma density by a constant
  below 1e-9;
- the exact marginal posterior of the one-way model equals the dense
  restricted likelihood up to a constant (1e-9), and the Gibbs posterior
  means of the log variances and of the intraclass correlation lie within
  four batch-mean standard errors of the two-dimensional grid values;
- coverage of the 95 % credible intervals for parameters drawn from the
  prior: one way 1.0000 (between), 0.9375 (within), 0.9750 (ICC) in 80 sets
  (MCSE 0.024); crossed 0.92, 0.92, 0.96, 0.96 (part, operator, interaction,
  repeatability) in 50 sets (MCSE 0.031); at a fixed truth 0.8625, 0.9375 and
  0.8875 for the between variance, the within variance and the ICC (80 sets);
- bootstrap by parts against readings on a known model of 20 parts, 60
  studies: coverage of the gauge variance 0.917 against 0.617, of the percent
  contribution 0.883 against 0.283 and of the part variance 0.883 against
  0.083 (MCSE about 0.04); the repeatability is unbiased over the 27
  resamples of three parts at 1e-12;
- run lengths: `1 / p` equals `1 / (2 Q(L))` at known parameters (1e-12) and
  a simulated mean of geometric runs (3.634 against 3.642, standard error
  0.028); the average for ten subgroups of five at `L = 2` is 21.1802 against
  21.254 from whole simulated charts (standard error 0.199) and 21.1639 from
  a Monte Carlo average over the estimates (standard error 0.022, scratch
  run); the known-parameter limit as `m` grows from 50 to 100000 at `L = 3`
  (monotone decrease, relative difference below 5e-4 at 100000, quadrature
  change below 1e-8); the EWMA with `lambda = 1` equals the Shewhart value
  (1e-8), the conditional EWMA run length agrees with the Brook-Evans chain
  of `ewma_arl` (151 states, 2e-3), and the average for `m = 25`,
  `lambda = 0.2`, `L = 2.5` is 143.493 against 140.4 from 4000 simulated
  charts (standard error 4.7); the known-parameter value is 141.098.
