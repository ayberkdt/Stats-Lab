# 04 — Instrument response, acquisition effects and unified observation model [P0]

## Purpose

Use one physical-to-data generative model for design, calibration, inference, simulated acquisition and posterior predictive checking. The existing `ObservationLaw` already models several noise families; compose it with physical instrument effects instead of duplicating it.

Terms follow the VIM (R01): indication, instrumental bias, drift, resolution, discrimination threshold and dead band. The measurement-model view follows GUM-6 (R08), and the dynamic view follows R17, R18 and R125.

## Mathematical contract

The chain has three stages:

- physics: `q = f(theta, d, env) + delta_phys`;
- instrument: `r = h(q, phi, env, history)`;
- acquisition: `z = Q(clip(r + e_analog)) + e_digital`, if a specific hardware model supports this order.

There is no universal order. The chain declares each stage and where the noise enters; quantization after clipping differs from clipping after quantization. `phi` contains uncertain calibration parameters. `delta_phys` is physical model discrepancy, not instrument noise.

For a stateful sensor, define:

- the state update `s_{k+1} = F(s_k, q_k, dt, phi)` and the output `r_k = G(s_k, q_k, phi)`;
- the initial state and the reset boundary.

Distinguish the predicted latent true response from the observed output. The measurement model includes controlled-input uncertainty: actual run settings may differ from target settings.

## Core components

### Static response

- Affine gain and offset, polynomial and monotone tabulated response.
- Calibration range with extrapolation warnings.
- Saturation bounds, dead band, and backlash or hysteresis with explicit initial memory.
- Misalignment and cross-axis coupling (small-angle approximation only when justified).
- Temperature and pressure dependence, drift and random walk, aging, loading and cross-sensitivity.

### Noise

- Analog white or colored noise, heteroscedastic noise, outlier mixtures, cross-channel and shared-reference effects.
- Noise PSD and variance carry distinct units.
- Use the inverse laws for Gaussian, t, Poisson/counting and censored observations, with normalized likelihood and correct support.
- Unknown noise parameters are inference variables, not hidden fitted constants.

### Quantizer

The quantizer has a step Δ, a rounding convention, a code range and clipping.

- The exact probability of code k is the integral of the analog density over its bin, with the tails assigned to the saturated end codes. For a Gaussian, `P(k | mu, sigma) = Phi((upper - mu)/sigma) - Phi((lower - mu)/sigma)`, evaluated with a stable tail and log-difference.
- The uniform-noise variance Δ²/12 is a conditional approximation under appropriate conditions. It is not valid for a nearly constant undithered signal or under saturation.
- Averaging does not remove quantization error without noise. For a constant input 0.3 steps above a code, every reading is the same code, so the mean of any number of readings is biased by -0.3 step with zero spread. Input noise of 0.1 step leaves a bias of -0.277, noise of 0.5 step leaves -0.002, and noise of 1 step removes it, with variance sigma² + Δ²/12 (FX-04-QUANT-AVERAGING: -0.3, -0.27725, -0.0021772, -8.09892e-10). The library reports the resolution bound and the possible bias instead of s/sqrt(n) when the readings do not span several codes.
- Quantization loses information about `mu`. The likelihood must use the bin probabilities, not the code value treated as exact (FX-04-ADC: a five-code quantizer with unit step, mu = 1.2 and sigma = 0.6 retains Fisher information 2.17134 of the analog 2.77778, a ratio of 0.781683; the uniform approximation variance is 0.0833333).
- Dither restores the validity of the uniform model only under conditions the chain must declare.
- Preserve the raw integer code and its status.

### Temporal and spatial effects

- **Sampling:** an explicit sampling operator (instantaneous versus exposure average), delay, jitter, clock offset and scale, acquisition bandwidth, integration window and dropout.
- **Spatial:** weighted area or volume measurement, point-spread operator and finite sensor footprint.
- A linearized operator requires its discrete adjoint. Validate weights and normalization.

### `InstrumentSpec` and `MeasurementChain`

`InstrumentSpec` carries ID, serial number, range, resolution, response, environmental validity, calibration link and limitations. "Accuracy ±a" is not automatically a standard uncertainty: it needs provenance and a distribution or coverage (see the Type B rules in 03).

`MeasurementChain` composes ordered operators and exposes `simulate`, `predict_latent`, `log_likelihood` and, where possible, `linearize`.

- Non-invertible or non-differentiable operations expose capability flags.
- Use the exact marginalized likelihood where possible. Otherwise label the inference approximate and propagate latent variables explicitly.

## Test matrix

1. **Affine sensor with shared offset.**
   - Analytic mean and covariance (reuse FX-02-SHARED-REF).
   - Invert with noiseless nonzero gain. Reject zero gain and an ambiguous nonlinear inverse.
   - A misalignment rotation preserves the vector norm when the exact rotation is used. Check handedness and frame.
2. **ADC.**
   - Bin probabilities sum to 1 including saturation, and tail masses agree with independent quadrature (FX-04-ADC).
   - Cover near-boundary inputs, tiny and large sigma, repeated constant input and negative values; averaging a constant input without noise keeps its bias (FX-04-QUANT-AVERAGING).
   - Never replace a saturated observation by the exact endpoint in the likelihood.
   - Compare against the Δ²/12 approximation only in a dithered or wide-distribution regime.
   - The quantized Fisher information never exceeds the analog information.
3. **Gain, temperature and drift.**
   - Reproducible draw scopes, and correlation from a common source.
   - A state reset behaves differently from a continuous campaign.
   - Hysteresis is path dependent. History-dependent outputs never get a falsely independent likelihood.
4. **Linear operators.**
   - Adjoint dot check for a linear sensor operator.
   - Finite-difference Jacobian away from nonsmooth points.
   - Sampling and exposure of constant and linear signals.
   - An unsupported derivative at a threshold returns a warning.
   - Likelihood normalization, and synthetic calibration coverage on known parameters.
5. **Integration.**
   - The chain `ExperimentDesign` uses to simulate data is consumed unchanged by the `InverseStudy` adapter.
   - Hold out one run.
   - Show that naive sensor-ignorant inference is biased on a predeclared synthetic case, without claiming general superiority.

## Safety and scope

- Models are analytical instrument surrogates, not certified instrument drivers.
- The user provides hardware limits and calibration evidence.
- No automated physical test commands are issued.
- Document wherever the noise model is not identified from data.

**Sources:** R01, R08, R17, R18, R125.
