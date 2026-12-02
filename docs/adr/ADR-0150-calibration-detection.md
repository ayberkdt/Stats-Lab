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
