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

1. **`measurement.polynomial`** fits `z = sum_k beta_k (x - x_0)^k` by
   Householder QR on a column-scaled design [EQ-MEAS-CAL-005], reusing
   `linalg.householder_qr`. Weights `1/u^2` are optional; the covariance
   convention (residual scale or stated uncertainties) is named in the
   result. `predict` returns the value, the standard uncertainty of the
   fitted function and an `extrapolated` flag; it never refuses a value
   outside the range, and never hides that it is outside.
2. **`measurement.detection`**:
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

3. **`measurement.calibration_models`** collects the analyses that the
   published examples need beyond the straight-line ladder and the
   polynomial fit. It reuses `polynomial_calibration`, `deming_line`,
   `ols_line`, `fieller_set` and the `optimization` solvers; it adds:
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
4. **`risk.conformity`** gains `global_conformity_risks_relative_noise`,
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
