# ADR-0149: Instrument response, quantization and the observation chain

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 04 of the measurement roadmap asks for one model from the
physical quantity to the recorded data: instrument response, analog noise,
clipping and quantization, dynamic and spatial effects, used unchanged for
simulation and for the likelihood. Two published-practice errors drive the
design: treating a quantized or saturated code as an exact value, and
reducing the uncertainty of a steady quantized reading by `s / sqrt(n)`.

## Decision

1. **New module `measurement.instruments` (layer 5)**, with no new
   dependencies:
   - `Quantizer`: round-to-nearest codes with optional clipping, raw codes
     and saturation status, exact code probabilities by stable tail
     log-differences, the log-likelihood of codes and the Fisher information
     a quantizer keeps [EQ-MEAS-INST-001];
   - `Quantizer.reading_moments` and `resolution_assessment`, which reports
     the resolution bound and a possible bias instead of `s / sqrt(n)` when
     readings do not span several codes [EQ-MEAS-INST-002];
   - `AffineResponse`, `PolynomialResponse` (inverse only when unique in the
     calibrated range), `dead_band`, `Backlash` (explicit initial memory),
     `rotation_matrix` and `small_angle_rotation` [EQ-MEAS-INST-003];
   - `FirstOrderSensor` with resets [EQ-MEAS-INST-004];
   - `ExposureOperator` with a matrix-free adjoint [EQ-MEAS-INST-005];
   - `affine_observation_covariance` and `GaussianQuantizedChain` with
     `simulate`, `predict_latent`, `log_likelihood`, `fit_latent` and
     capability flags [EQ-MEAS-INST-006].
2. **Fixed stage order in the chain**: response, analog noise, clipping,
   quantization. Other orders are not silently assumed; a different
   hardware order needs its own chain.
3. **`min_codes = 3`** in `resolution_assessment` is a library convention,
   stated as such, not a published threshold.

## Consequences

- Colored and heteroscedastic noise, drift and random-walk models,
  temperature dependence, cross-axis coupling, timing jitter, dither
  conditions, a general `MeasurementChain` of arbitrary operators, the
  `InstrumentSpec` record and the adapter to `inverse.InverseStudy` remain
  open in work package 04.
- `PolynomialResponse.inverse` finds roots by sign changes on a grid and
  does not detect a double root that touches the indication.

## Verification evidence

`tests/test_measurement_instruments.py`, with fixture IDs in the test names:

- FX-04-ADC: the five code probabilities against the closed form and the
  stored values, tail masses against independent quadrature, the Fisher
  information 2.171342016 of 2.777777778 (ratio 0.7816831257), information
  below the analog value for 35 combinations of mean and spread, saturated
  codes scored by their tail mass, finite far-tail likelihoods, and the
  biased mean of codes beside the unbiased likelihood estimate (simulation
  within four standard errors).
- FX-04-QUANT-AVERAGING: bias and variance for the five noise levels, a
  noiseless average that keeps `-0.3`, and a simulation check at 0.25 and
  0.5 step.
- FX-02-SHARED-REF: covariance `[[5, 4], [4, 5]]`, difference 2, mean 4.5.
- Analytic checks: affine and polynomial inverses, refusal of zero gain and
  ambiguous inverses, play path dependence, rotation norm, handedness and
  determinant, the small-angle stretch, the first-order step response with
  a reset, and the adjoint dot test.

References: [REF-JCGM-200-2012], [REF-JCGM-GUM-6-2020].
