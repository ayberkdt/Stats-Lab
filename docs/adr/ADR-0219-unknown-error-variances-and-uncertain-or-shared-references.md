# ADR-0219: Unknown error variances, uncertain references and a shared reference

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.calibration.calibration_structural.bayesian_eiv_line` samples a straight line
with latent reference values for error variances that the caller states. Work
package 5 of the measurement roadmap asks for the Bayesian errors-in-variables
line to learn those variances from the data, and for calibrations whose
reference values are themselves uncertain, including a single reference value
that every standard or every laboratory shares. The existing weighted line and
`dark_uncertainty_tests.consensus_with_reference_uncertainty` treat the
reference uncertainty as independent between points and, for the line, as
absent.

## Decision

1. **New module `measurement.calibration.calibration_eiv_variances` (layer 5)**, standard
   library only. It imports `measurement.calibration.calibration_structural` and
   `measurement.calibration.dark_uncertainty_tests` and edits neither.
2. **Unknown error variances with replicate readings** [EQ-MEAS-CAL-050],
   [EQ-MEAS-CAL-051]. `EivVariancePrior` adds independent inverse-gamma laws on
   the variance of a single reference reading `vx` and of a single indication
   reading `vz` to the existing `EivPrior`. Every point carries one or more
   readings of each quantity; at least one point needs two readings of each,
   otherwise the variances are identified by the prior alone and the sampler
   refuses. `eiv_replicate_log_joint` sums the raw readings;
   `eiv_replicate_full_conditional` returns each block as a conjugate law (the
   latent values and the line use the point means with precisions `m_i / vx`
   and `k_i / vz`; `vx` and `vz` are inverse-gamma with the within-point sums of
   squares). `bayesian_eiv_line_replicates` is the Gibbs sampler and
   `eiv_replicate_coverage_study` simulates the coverage of the credible
   intervals of the slope and of both variances with binomial Monte Carlo
   standard errors. All formulas are derived here.
3. **Uncertain reference values** [EQ-MEAS-CAL-052]. `uncertain_reference_line`
   treats the stated reference value as `x_i` with standard uncertainty `r_i`,
   so the indication variance is `uz_i^2 + b^2 r_i^2`: it depends on the slope.
   The estimate maximises the likelihood profiled over the intercept (or with
   the intercept integrated out, `restricted=True`) with the logarithm of the
   determinant in the criterion, which the effective-variance least squares of
   `gls_line` omits. The covariance is the inverse observed information. At
   zero reference uncertainty the closed form is the weighted line.
4. **A single reference value shared by all** [EQ-MEAS-CAL-053]. The shared
   error adds the rank-one term `b^2 s^2 1 1'` to the covariance of a line and
   `s^2 1 1'` to that of the laboratory results. By the Sherman-Morrison
   identity the generalised-least-squares weights are those of the diagonal
   part, so the consensus value, the restricted slope and intercept and the
   moment and restricted-likelihood estimates of `tau^2` are unchanged, and
   `s^2` (consensus) or `b^2 s^2` (intercept) is added to the variance.
   `consensus_with_shared_reference` refuses the maximum-likelihood estimator,
   whose `tau^2` does depend on the shared term.
5. **Studies** [EQ-MEAS-CAL-054]. `uncertain_reference_study` and
   `shared_reference_study` report bias and Wald or normal coverage on seeded
   simulations, beside the weighted line or the interval that ignores the
   reference uncertainty.
6. **Not decided here:** unknown variances with a single reading per point
   (identified only by the prior), a heteroscedastic or correlated structure of
   the readings, a Bayesian posterior (rather than the profile likelihood) for
   the uncertain-reference line, a shared reference in the x-direction of the
   latent-value sampler, a common reference error that varies with level, and
   the maximum-likelihood estimate of `tau^2` with a shared reference.

## Consequences

- The credible intervals depend on the prior of the variances; the study
  reports the shares with their standard errors and the prior, and a credible
  interval is not a confidence interval.
- With few replicates the posterior of `vx` and `vz` is wide and the
  inverse-gamma prior matters; a concentrated prior reproduces the
  known-variance sampler, which is the intended way to keep a stated variance.
- The maximum-likelihood slope of the uncertain-reference line has a small
  negative bias at 8 to 10 points (about 0.6 % in the seeded study, 2.5
  standard errors); the restricted estimate is smaller (1.3 standard errors).
  The covariance is an observed-information approximation and is not exact at
  small `n`.
- A shared reference value is confounded with the intercept (or the consensus
  value), so it widens that interval without entering the dark uncertainty;
  repeating the same reference cannot reduce `s`.

## Verification evidence

`tests/test_measurement_calibration_eiv_variances.py` (30 tests). Fixture
FX-05-DEMING supplies the data (the replicate readings are the fixture values
minus, at and plus fixed offsets, so every point mean equals the fixture value);
no roadmap fixture states these results, so the other expected values are
analytic or independent recomputations.

- Each new full conditional equals the normalised log joint on a grid:
  `xi_3`, `mu`, `(a, b)` on a two-dimensional grid, and `s`, `vx`, `vz` on a
  grid in `ln v`; log-density differences of `vx` and `vz` agree at 1e-10.
- With `vx` and `vz` fixed, the conditionals of the latent values (3 points),
  the line, `mu` and `s` equal those of `eiv_full_conditional` on the point
  means with `ux_i^2 = vx / m_i`: largest relative difference 2.1e-16.
- Concentrated prior (shape 1e7): posterior means of the slope, intercept, `mu`
  and `s` differ from `bayesian_eiv_line` by 0.85, 0.59, 1.52 and 0.40 combined
  Monte Carlo standard errors; `vx` draws have mean 0.1199999.
- Prior-draw coverage 94, 97 and 96 of 100 for the slope, `vx` and `vz`
  (binomial standard error 0.022); fixed-truth study 28 of 30 for the slope
  (0.933, Monte Carlo standard error 0.046), `vx` 0.967, `vz` 0.933.
- `uncertain_reference_log_likelihood` equals the dense-covariance value to
  1.1e-15; the simulated variance of an indication equals
  `uz^2 + b^2 r^2 + b^2 s^2` within 4 standard errors.
- Zero reference uncertainty: slope and intercept equal `york_line` with zero
  `u_x` to 1.1e-16 and 1.8e-15; a reference uncertainty of 1e-9 on the
  numerical path agrees to 3e-10 (slope).
- Restricted estimate: slope and intercept identical with and without
  `s = 0.8`; the dense `(X' Sigma^-1 X)^-1` of the closed-form path is matched
  to 1e-10; the consensus of seven laboratories with `s = 0.8` has `u(mu)`
  0.93508 against 0.48412, with `mu` 10.3689 and `tau^2` 1.43989 unchanged, and
  equals the dense generalised-least-squares value to 1e-12.
- Seeded line study (200 sets, `x = 1..8`, `b = 2`, `r = 0.5`, `s = 1`):
  slope bias -0.0111 (standard error 0.0102), Wald coverage 0.950 for slope and
  intercept (0.015) against 0.440 and 0.205 for the weighted line. Consensus
  study (1500 sets, 20 laboratories, `s = 1.5`): bias of `mu` 0.0075 (0.0386),
  coverage 0.9507 (0.0056) against 0.1173 (0.0083) when the shared reference is
  ignored.
