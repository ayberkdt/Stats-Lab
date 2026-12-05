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

1. **New module `measurement.signal.instruments` (layer 5)**, with no new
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

## Amendment: noise models, drift, jitter, dither and the instrument chain

Date: 2026-12-02.

### Context

The first decision left the colored-noise, drift, timing-jitter and dither
models, the `InstrumentSpec` record and a general operator chain open. Each
of them has a closed form that a spectrum, an Allan variance or an exact
finite sum can check, so no further fixture is needed beyond FX-04-ADC and
FX-04-QUANT-AVERAGING.

### Decision

1. **New module `measurement.signal.noise_models` (layer 5)**, standard library
   only:
   - `WhiteNoise` and `GaussMarkov` with autocovariance and sampled and
     continuous one-sided PSD [EQ-MEAS-NOISE-001];
   - `RandomWalk` (variance `q t`) and `LinearDrift` [EQ-MEAS-NOISE-002];
   - `FlickerApproximation`, a sum of Gauss-Markov terms of equal variance
     `A ln r` with log-spaced corners; `max_relative_error` reports its
     accuracy in the stated band [EQ-MEAS-NOISE-003];
   - `jitter_variance_first_order`, `sinusoid_jitter_mse` and
     `sample_with_jitter` with a clock offset and scale
     [EQ-MEAS-NOISE-004];
   - `Dither`, `dithered_reading` and `dither_moments` (exact moments of the
     error, conditions stated, a clipping quantizer refused)
     [EQ-MEAS-NOISE-005].
2. **New module `measurement.signal.instrument_chain` (layer 5)**:
   `AccuracyStatement` and `InstrumentSpec`; stage operators
   (`ResponseStage`, `DriftStage`, `NoiseStage`, `ClipStage`,
   `QuantizeStage`) and `MeasurementChain` with `simulate`,
   `predict_latent`, `log_likelihood`, `linearize` and capability flags
   [EQ-MEAS-NOISE-006].
3. **The stage order is declared, not assumed.** The chain accepts any order
   of deterministic and noise stages but requires a single quantizer as the
   last stage. `GaussianQuantizedChain` remains the fixed-order special case.
4. **The likelihood is exact or refused.** `MeasurementChain.log_likelihood`
   is the product of bin probabilities only for deterministic stages, one
   white Gaussian noise stage and a quantizer directly after it, without
   dither. Colored or random-walk noise, dither and a stage between the
   noise and the quantizer raise an error instead of returning an
   approximation.
5. **An accuracy is not an uncertainty.** `AccuracyStatement` converts a
   half-width to a standard uncertainty only with a stated distribution
   (and a coverage factor for a normal one) and a provenance text.
6. **The flicker approximation has a stated accuracy**, not an assumed one:
   with two terms per decade and corners 1.5 decades beyond the band it is
   within 1.0068 percent of `A / f` on `[1e-3, 1e-1]` and within 10.7
   percent with half a decade of margin.
7. **Each chain stage draws from its own generator** seeded, in stage order,
   from the caller's generator, so one seed reproduces a run.

### Consequences

- The `InverseStudy` adapter is not provided. `workflow` is layer 7 and
  `measurement` is layer 5, so the chain cannot import it; the roadmap also
  does not define the adapter interface beyond "consumes the chain
  unchanged". The chain exposes `simulate`, `predict_latent`,
  `log_likelihood` and `linearize` for a higher layer to wrap.
- Heteroscedastic noise, outlier mixtures, cross-channel noise, temperature
  dependence, cross-axis coupling and hysteresis inside the chain are not
  added; `Backlash`, `dead_band` and the rotations of `measurement.signal.instruments`
  remain separate operators.
- A sampled `FlickerApproximation` aliases when a corner lies above the
  Nyquist frequency; the band must lie well below `1 / (2 dt)`.
- A random-walk drift inside a chain is a `NoiseStage` holding a
  `RandomWalk`; its likelihood is not the product of bin probabilities.

### Verification evidence

`tests/test_measurement_noise_models.py` (59 tests). No new fixtures; every
expected number is a closed form recomputed at relative 1e-12 or a seeded
Monte Carlo check within 4.5 standard errors of one:

- Gauss-Markov: autocovariance `sigma^2 phi^|l|`; the PSD integrates to
  `sigma^2`; the continuous limit at relative 1e-5; simulated variance and
  lag 1, 5, 10 covariances from 6000 records; decay `2 phi^k` from an
  explicit initial state; Welch band means within 12 percent of the closed
  form.
- Random walk: variance `q t` at lags 4, 16 and 40; the PSD slope -2; a
  linear frequency drift gives the Allan variance `D^2 tau^2 / 2` at
  relative 1e-9; white noise gives `sigma^2 / m`.
- Flicker: term variance `A ln r`; accuracy 1.0068 percent (bound 1.1
  percent) and 10.7 percent for half a decade of margin; the simulated
  Allan variance matches the integral of the model density, which lies
  within 5 percent of `2 ln 2 A`.
- Jitter: `(dx/dt)^2 sigma_t^2` for a sinusoid and `A^2 (1 -
  exp(-omega^2 sigma_t^2 / 2))` after phase averaging, the latter against 200000
  draws.
- Dither: exact moments `h^2 f (1 - f)`, `h^2 / 4` and `h^2 / 12` at relative
  1e-12 for three quantizers; dithered averaging removes the `-0.3` step
  bias that an undithered constant keeps.
- Chain: likelihood equal to the `GaussianQuantizedChain` sum; refusals;
  stage order; the finite-difference Jacobian of a polynomial response;
  warnings at a clip bound and outside the calibrated range.

References: [REF-JCGM-200-2012], [REF-JCGM-100-2008], [REF-ALLAN-1966].
