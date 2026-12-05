# ADR-0150: Polynomial calibration, detection capability and ratio confidence sets

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

ADR-0146 added straight-line calibration (OLS, Deming, York) and first-order
inverse prediction. Work package 05 of the measurement roadmap also asks for
calibration functions of higher degree with weighted fits, an explicit
treatment of predictions outside the calibrated range, detection decisions
and limits, and exact confidence sets for the ratio that every inverse
prediction is.

## Decision

1. **`measurement.calibration.polynomial`** fits `z = sum_k beta_k (x - x_0)^k` by
   Householder QR on a column-scaled design [EQ-MEAS-CAL-005], reusing
   `numerics.linalg.householder_qr`. Weights `1/u^2` are optional; the covariance
   convention (residual scale or stated uncertainties) is named in the
   result. `predict` returns the value, the standard uncertainty of the
   fitted function and an `extrapolated` flag; it never refuses a value
   outside the range, and never hides that it is outside.
2. **`measurement.calibration.detection`**:
   - `normal_detection_limits` gives the critical value and the minimum
     detectable value for a known blank standard deviation
     [EQ-MEAS-DET-001];
   - `poisson_critical_count` gives the exact critical count for a known
     background and reports the achieved false-positive probability beside
     the normal-approximation rule, which exceeds `alpha` at small means
     [EQ-MEAS-DET-002];
   - `fieller_set` returns the exact shape of Fieller's set: bounded, one
     ray, two rays or the whole line [EQ-MEAS-DET-003]. An unbounded set is
     reported as such and never truncated.

## Consequences

- Nonlinear and multichannel calibration, Bayesian errors-in-variables,
  multiple-use calibration intervals and calibration design remain open in
  work package 05.
- Detection limits with an estimated blank standard deviation (t-based) and
  heteroscedastic signals are not covered.

## Verification evidence

`tests/test_measurement_calibration_detection.py`, with fixture IDs in the
test names:

- FX-05-GUM-H3: the coefficients, their uncertainties and correlation,
  residual standard deviation, the eleven fitted values, the prediction at
  30 °C with its uncertainty and the extrapolation flag; centring at the
  mean removes the correlation and leaves the prediction uncertainty
  unchanged.
- FX-05-STRD-NORRIS and FX-05-STRD-PONTIUS: every certified estimate,
  standard deviation and residual standard deviation to at least nine
  significant digits.
- FX-05-LOD-NORMAL, FX-05-LOD-POISSON and FX-05-FIELLER (four shapes; the
  estimate belongs to the set in 2000 random cases).

References: [REF-JCGM-100-2008, Section H.3], [REF-NIST-STRD-LLS],
[REF-CURRIE-1968], [REF-FIELLER-1954].

## Amendment: worked calibration examples

Date: 2026-12-02. The remaining fixtures of work package 05 and the one
conformity fixture of work package 14 that were open after the decisions
above are reproduced. Nothing in decisions 1 and 2 changes.

### Decision

3. **`measurement.calibration.calibration_models`** collects the analyses that the
   published examples need beyond the straight-line ladder and the
   polynomial fit. It reuses `polynomial_calibration`, `deming_line`,
   `ols_line`, `fieller_set` and the `numerics.optimize` solvers; it adds:
   - `information_criteria`, `chi_square_from_rmsr` [EQ-MEAS-CAL-006]: AIC,
     AICc and BIC with the formulas written out, because published tables
     differ by a factor of two; `polygon_area` and `fourier_curve_area`
     [EQ-MEAS-CAL-007] return the signed area, so the orientation of the
     boundary is part of the result;
   - `proportional_eiv_fit` and `proportional_eiv_monte_carlo`
     [EQ-MEAS-CAL-008]: the slope through the origin from the profiled
     criterion, with its curvature uncertainty and a seeded check;
   - `polynomial_degree_tests`, `polynomial_coefficient_tests`,
     `real_polynomial_roots` and `invert_polynomial_in_range`
     [EQ-MEAS-CAL-009]: nested F tests and the inversion of a calibration
     polynomial. The root is selected by the calibrated range and the call
     raises `CalibrationInversionError`, carrying all roots, when none or
     several lie in it;
   - `poisson_jeffreys_posterior` and `poisson_goodness_of_fit`
     [EQ-MEAS-CAL-010]: the exact gamma posterior and the pooled chi-square
     test;
   - `logistic_ratio_fit` [EQ-MEAS-CAL-011]: a logistic regression whose
     ratio `-a/b` is the measurand, with the delta-method uncertainty,
     `fieller()` (through the existing `fieller_set`), `profile_drop` and
     `profile_set`, and an exact `exact_bootstrap` over all outcome
     patterns. A set that is not bounded is reported as such;
   - `guenther_possolo_fit`, `guenther_possolo_monte_carlo` and
     `boxplot_rule` [EQ-MEAS-CAL-012]: the calibration with Student-t ratio
     terms; the boxplot rule returns the values it removed;
   - `origin_line_fit` and `origin_line_posterior` [EQ-MEAS-CAL-013],
     [EQ-MEAS-CAL-014]: the line through the origin by ordinary and
     inverse-variance weighting with propagated uncertainty and
     Welch-Satterthwaite degrees of freedom, and the Bayesian marginal
     posterior by quadrature. The weighting is recorded in the result;
   - `bootstrap_pairs`: a seeded pairs bootstrap of any slope statistic.
4. **`engineering.risk.conformity.scalar`** gains `global_conformity_risks_relative_noise`,
   `specific_conformity_risks_relative_noise` and
   `acceptance_limit_for_producer_risk` [EQ-MEAS-CONF-003] for a positive
   measurand with a population prior and a standard deviation proportional
   to the measured value. That likelihood is not a normalized density in the
   measured value, so the joint density is normalized numerically and the
   constant is returned. The substitution `w = q / m` turns the double
   integral into one quadrature of a function that does not depend on the
   true value. The relative standard deviation is limited to 0.08 (the
   integration range of `w` must stay positive).

### Consequences

- Nonlinear (non-polynomial) calibration functions, calibration with
  correlated reference standards, multiple-use intervals, and the general
  Bayesian errors-in-variables posterior remain open in work package 05.
- `exact_bootstrap` fits `2^n` patterns and is limited to `n <= 16`; the
  patterns without a maximum-likelihood estimate (separation) are fitted by
  a capped damped iteration, and their probability is returned beside the
  distribution, so the user sees how much of it rests on them.
- The Monte Carlo uncertainty of `guenther_possolo_monte_carlo` depends on
  how the ratio uncertainty of the unknown enters; the function takes it as
  an argument rather than assuming one.

### Verification evidence

`tests/test_measurement_calibration_examples.py`, fixture IDs in the test
names; stored values are compared within half a unit of their last digit
unless stated.

- FX-05-GUM5-EX11: stated-formula criteria at degree 1 are 76.51, 77.73
  and 90.5; all three criteria, stated and printed, select degree 2; the
  printed AIC is 0.50 of the stated formula at degree 1 and the AICc ratio
  rises from 0.50 to 0.67 at degree 15 (so a different convention was
  printed); the Fourier area of the ellipse with axes 3 and 2 is 18.8496
  (positive counterclockwise, negative clockwise); the shoelace area of an
  inscribed 1500-gon is 18.8495 (the fixture does not state its vertex
  count); the crude rectangle estimate is 66 with u = 10.97. The Fourier fits
  and the Monte Carlo result of the example are not reproduced (the
  coordinates are in a figure).
- FX-05-TN1900-E17: beta = 2.428724e-05, S = 6.16515, all sixteen fitted
  true values, u(beta) = 2.3311e-08 from the curvature against the stored
  Monte Carlo 2.331e-08 (relative 1e-3) and the published 2.3389e-08 within
  5 %, predictions 1.7001 and 8.9863 with u 0.001632 and 0.008625.
- FX-05-TN1900-E7: the four coefficients, residual SD 0.01207, SD with the
  cable term 0.01568, p values 0.2, 1.13e-10, 0.0117 and 0.0024, nested F
  p values 0.0024 (degree 3 over 2) and 0.0868 (degree 4 over 3), the roots
  -135.139, 27.5411 and 170.576 at 27.68, the roots -135.143, 27.5408 and
  170.568 from the four-digit printed coefficients, and the explicit
  failure for zero and for three roots in range.
- FX-05-TN1900-E25: posterior mean 4.6813 (stored to four decimals; the
  exact value 4.68125 sits on the rounding boundary), sd 0.1082, 95 %
  interval 4.472 to 4.896, variance 4.458 with denominator `m`, chi-square
  4.389 on 8 degrees of freedom, p = 0.82 with the classes 0-1, 2, ..., 9
  and 10 or more.
- FX-05-TN1900-E27: alpha = -14.498, beta = 0.035335, v50 = 410.287,
  u = 16.15, z = 1.454, the Fieller coefficient A = -0.001019 (the 95 % set
  is the whole line), the profile drop 1.239 in the limit and at most 1.273
  on 0 to 1000 m/s against the threshold 1.921, and the exact bootstrap:
  robust SD 16.74, percentile interval 326.0 to 484.3, 0.916 inside 360 to
  460 m/s and 0.112 outside the tested velocities. The printed interval 360
  to 460 m/s is not reproduced. The upper percentile sits on the boundary of
  a tie group (484.21 up to cumulative probability 0.97510, 484.34 after);
  it agrees with the stored 484.3 only because the 1.35 % of separated
  patterns are fitted by the capped iteration of `exact_bootstrap`.
- FX-05-TN1900-E16: the Deming slope 0.525331 and the OLS slope 0.525311
  after the transform `log(1 + delta/1000)`, and a 4000-draw pairs
  bootstrap with u = 0.0018 and an interval within 0.0004 of 0.52186 to
  0.52892.
- FX-05-TN1900-E18: the slope 49.6165, the intercept 0.30793 against the
  stored 0.307933 (the criterion changes by 5e-9 between the two, so the
  stored intercept is reproducible only to about 5e-6), the two boxplot
  outliers 0.9951852 and 0.9885518, c = 49.5169, and a 300-draw Monte
  Carlo with total u within 0.01 of 0.20. The printed calibration-only u of
  0.12 combined with 0.19 gives 0.2247, not 0.20, and is inconsistent; the
  total of 0.20 allows a calibration part between 0.044 and 0.077. The
  fixture's calibration part 0.0578 is reproduced in order of magnitude
  (0.06) only when the unknown's ratio uncertainty is the dispersion of its
  retained ratios; the draw is not reproducible in detail.
- FX-05-GUM5-EX9: OLS 1.01065 (u 0.001521, nu_eff 2.72, interval 1.00551 to
  1.0158), WLS 1.00849 (u 0.0007652, nu_eff 13.3, interval 1.00685 to
  1.01014 with nu = 14; with 13.3 the lower end rounds to 1.0068), vague
  posterior 1.00921 (sd 0.001063, 1.00701 to 1.01121) and informative
  posterior 1.00909 (sd 0.0008736, 1.00731 to 1.01076).
- FX-14-GUM5-EX10: the global risks reproduce the printed percentages
  (0.002 % and 5.8 % at 0.17; 0.5 % and 0.9 % at 0.2; 1.7 % at 0.22) and
  the specific risks 0.1426 (at 0.190) and 0.1133 (at 0.225) to the stored
  digits; the limit for a producer risk of 0.1 % is 0.2211, so 0.22 is
  necessary but not sufficient. The stored pairs of 2-D grid values
  (1.982e-05, 0.05793; 0.004993, 0.009108; 0.0169, 0.001148) differ from the
  quadrature of this module by 0.3 % at most; the module's values
  (1.98790e-05, 0.057811; 0.0049845, 0.0090930; 0.016862, 0.0011477) agree
  with an independent nested quadrature to 1e-6 relative, and with the stored
  0.004987 to 0.05 %.

References: [REF-JCGM-GUM-5-2026], [REF-POSSOLO-2015], [REF-AKAIKE-1974],
[REF-SCHWARZ-1978], [REF-HURVICH-TSAI-1989], [REF-FIELLER-1954],
[REF-EFRON-1979], [REF-WELCH-1947], [REF-SATTERTHWAITE-1946],
[REF-MCCULLAGH-NELDER-1989], [REF-JCGM-106-2012].

## Amendment: nonlinear calibration, correlated standards, multiple-use intervals and design

Date: 2026-12-02. The items that the preceding amendment left open in work
package 05 are added in `measurement.calibration.calibration_nonlinear`; nothing in
decisions 1 to 3 changes.

### Decision

4. **Nonlinear calibration.** `nonlinear_calibration_fit` fits a
   `ResponseModel` (`four_parameter_logistic`, `exponential_response`, or a
   user-built model with value, gradient, slope and optional closed-form
   inverse) by Levenberg-Marquardt through `numerics.optimize.least_squares`, with
   the Gauss-Newton covariance of `numerics.optimize.gauss_newton_covariance`
   under a named convention (`known-sigma` or `residual-scale`).
   `nonlinear_inverse_prediction` inverts by the closed form or a bracketed
   root that must be unique (`CalibrationInversionError` otherwise), gives
   the implicit-function delta-method uncertainty split into the indication
   and coefficient parts, flags an extrapolated result and, on request, a
   Monte Carlo over Gaussian draws of the coefficients and the indication
   with its relative gap [EQ-MEAS-CAL-015].
5. **Correlated standards.** `gls_line` minimises the profiled joint
   Mahalanobis distance `r' (Sz + a^2 Sx)^-1 r` with a full covariance of the
   reference values, through whitened Gram-Schmidt for fixed `a` and
   Levenberg-Marquardt over `(a, b)` when `Sx` is non-zero. It reports the
   effective-variance covariance and the one scaled by `S / (n - 2)`.
   `correlated_standards_study` inverts the fit with and without the
   correlation and returns the uncertainty ratio [EQ-MEAS-CAL-016]. Cross
   covariance between reference and indication errors is not modelled.
6. **Single-use and multiple-use intervals.** `calibration_inverse_interval`
   returns the exact Fieller set for one future indication, or with
   `multiple_use=(P, alpha)` a Working-Hotelling band plus a chi-square bound
   on the error standard deviation, combined by Bonferroni. The result names
   its procedure and guarantee: with confidence at least `1 - alpha` over the
   calibration at least a proportion `P` of an unlimited number of future
   intervals cover; it is conservative, in the Scheffe family, and is not the
   exact interval of Lieberman, Miller and Hamilton [EQ-MEAS-CAL-017].
   Unbounded sets are reported as unbounded, never truncated.
7. **Design.** `line_calibration_design` and `design_variance_factor` give
   the first-order variance factor of the inverse prediction for a
   straight-line design, the c-optimal masses `(1 +- u0)/2` at the two ends,
   the best integer split by enumeration and the equal-split and two-run
   closed forms [EQ-MEAS-CAL-018].

### Consequences

- The multiple-use interval is wider than the exact interval would be; the
  Bonferroni split of `alpha` is a choice, not an optimum. An exact
  Lieberman-Miller-Hamilton interval, an inverse (Krutchkoff) estimator and a
  Bayesian calibration estimator are not started.
- The correlated-standards covariance ignores the dependence of the effective
  covariance on the slope. A general nonlinear errors-in-variables fit
  (orthogonal distance regression), a Bayesian errors-in-variables posterior
  and dark uncertainty remain open in work package 05.
- The logistic and exponential start heuristics can fail on unusual data; the
  caller can pass `theta0`. A nonlinear model with several roots in the
  bracket is refused, not resolved.
- The Levenberg-Marquardt Jacobian of `gls_line` is by finite differences.

### Verification evidence

`tests/test_measurement_calibration_nonlinear.py`. Stored values are compared
within half a unit of their last digit; other numbers are formulas recomputed
in the tests.

- FX-05-INVERSE: the nonlinear inverse with a linear model gives x = 3 and
  u = 0.1368393218, gradient (0.5, -0.5, -1.5) in the fixture order, and a
  Monte Carlo of 40000 draws within 4 standard errors of the full-size 0.1382
  with a positive relative gap.
- FX-12-COPT-CALIBRATION: equal-weight factor 1.36, c-optimal factor 1.0,
  mass 0.8 at the upper end and determinant 0.64; the best integer split of
  ten runs is eight at the upper end.
- Four-parameter logistic: parameters recovered to 1e-9 relative and the
  closed-form inverse equal to the formula to 1e-8 on noise-free data; the
  closed form and the bracketed root agree to 1e-9; the delta method equals a
  20000-draw Monte Carlo within 4 standard errors at small noise.
- GLS: a diagonal covariance equals weighted least squares to 1e-12; a full
  AR(1)-type indication covariance matches an exact rational dense solve to
  1e-11; a fully shared reference error leaves the slope at the OLS value and
  adds `a^2 u^2` to the intercept variance, which enters the inverse
  prediction as the closed form to 1e-9.
- Single-use limits satisfy the defining equation to 1e-9 and have coverage
  0.946 against 0.95 in 3000 seeded simulations (4 standard errors allow
  0.016). Multiple-use limits satisfy the band equation to 1e-9, the factors
  satisfy `F`- and chi-square-tail identities to 1e-9, and in 2000 seeded
  calibrations the population coverage reaches P = 0.95 at five reference
  values in 0.988 of them, against 0.614 for pointwise single-use intervals.

References: [REF-JCGM-100-2008], [REF-JCGM-101-2008], [REF-MORE-1978],
[REF-FIELLER-1954], [REF-SCHEFFE-1973], [REF-LIEBERMAN-MILLER-HAMILTON-1967],
[REF-OSBORNE-1991], [REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004].

## Amendment: value of information beyond the normal case

Status: accepted, 2026-12-02. Conformity decisions and the value of the next
measurement live in `engineering.risk.conformity.scalar` (first decision of this record); this
amendment adds `engineering.risk.decision.value_of_information` and changes nothing decided above.

### Context

`engineering.risk.normal_value_of_information` gives EVPI and EVSI in closed form for a
normal prior, a normal observation and a value linear in the measurand.
Defect rates, positive quantities with a limit and decisions with a nonlinear
value need other priors and other observation models, and the roadmap asks
for the optimal sample size, not only the value of one given sample.

### Decision

8. **General normal-prior value of information.**
   `normal_prior_value_of_information` takes any accept value `u(theta)`
   (rejecting is worth zero), a normal prior and a normal observation, and
   returns `ValueOfInformation` (prior value, EVPI, EVSI, cost, net value,
   method). The three expectations are Gauss-Legendre quadrature of the
   Gaussian-weighted integrand on plus or minus 12 standard deviations in
   panels of width two; the kinks of `max(., 0)` are located by a sign-change
   scan and Brent root finding and become panel edges. A clearly negative EVSI
   (below `-1e-10`) raises `ArithmeticError`; a smaller negative rounding
   value is kept, not clipped [EQ-MEAS-VOI-003].
9. **Lognormal measurand.** `lognormal_value_of_information` handles
   `q = exp(L)` with a normal measurement of `L` and the value `a (K - q)`,
   by the exact put-type formula (default) or by the quadrature of decision 8
   [EQ-MEAS-VOI-004].
10. **Defect rate.** `beta_binomial_value_of_information` handles
    `theta ~ Beta(a, b)` and a binomial sample by exact enumeration of the
    `n + 1` outcomes with the beta-binomial law. A linear value gives closed
    forms (incomplete beta for EVPI, posterior mean for EVSI); a callable
    value uses quadrature for every expectation [EQ-MEAS-VOI-005].
11. **Sample size.** `optimal_sample_size` enumerates `n = 0, ..., N` and
    returns the table, the best `n` (smallest on ties; `0` when nothing pays)
    and a flag when the best `n` is the largest searched.
    `beta_binomial_optimal_sample_size` and
    `lognormal_optimal_sample_size` (repeats of noise variance `r / n`) wrap
    it [EQ-MEAS-VOI-006].

### Consequences

- The optimal size holds only under the stated prior, value, cost model and
  search limit; it is a decision aid, not a certificate. The quadrature misses
  a root of `u` outside the scanned range and does not handle a value that is
  discontinuous between scan points.
- Regression-based partial EVPI for many uncertain inputs, nested Monte Carlo
  with its minimization bias, multi-action and sequential (stopping) problems,
  a retest or redesign action and correlated or non-normal observation errors
  are not started.
- `engineering.risk.decision.value_of_information` imports the Gauss-Legendre helper that
  `engineering.risk.conformity.scalar` keeps private.

### Verification evidence

`tests/test_risk_value_of_information.py`. Stored values are compared within
half a unit of their last digit; other numbers are formulas recomputed in the
tests.

- FX-14-EVPI-EVSI: EVPI 0.2667612421 and EVSI 0.1974780654 by quadrature;
  equal to `normal_value_of_information` at relative 1e-8 on four parameter
  sets (the differences are near 1e-15); perfect information gives
  `EVSI = EVPI`, a useless observation zero; `0 <= EVSI <= EVPI`, decreasing in
  the noise.
- FX-14-CAL-VS-REPEATS: `r_eff` 0.6 and 0.5454545455, EVSI 0.1878311337 and
  0.1929716729, net values 0.1678311337 and 0.1789716729 by quadrature.
- Lognormal: closed form and quadrature agree at relative 1e-8 on four
  parameter sets; a 150000-draw seeded simulation agrees within four standard
  errors.
- Beta-binomial: Beta(1, 1) with `c = 1/2`, `n = 1` gives EVPI 1/8 and EVSI
  1/12; integer shapes equal exact `Fraction` arithmetic to 1e-12; closed and
  quadrature paths agree to 1e-9; a nonlinear value `0.1 - theta^2` equals
  exact moments (EVSI) and beta distribution functions (EVPI) to 1e-9; EVSI
  does not decrease with `n` and its gap to EVPI shrinks from `n = 40` to
  4000.
- Sample size: the normal-case optimum equals brute force over the closed
  form and the quadrature; a high cost gives `n = 0`; free sampling is flagged
  at the upper bound; ties give the smaller `n`.

References: [REF-HOWARD-1966], [REF-RAIFFA-SCHLAIFER-1961],
[REF-ADES-LU-CLAXTON-2004], [REF-DAVIS-RABINOWITZ-1984].
