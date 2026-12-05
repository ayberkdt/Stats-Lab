# ADR-0204: Quantized chains with mixed noise, play scans, influence quantities and a hold-out run

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.signal.instrument_chain` and `measurement.signal.chain_stages` hold
the stages of an observation chain, and `workflow.chain_inverse` and
`workflow.likelihood_adapter` turn a chain into the pieces of an inverse
study. Work package 04 of the measurement roadmap still lacked the exact law
of a quantized reading when the noise before the quantizer is heteroscedastic
or a mixture (the base chain refuses that likelihood), a play operator whose
state is carried along a time-ordered scan and that the inverse adapter
accepts, a temperature, cross-sensitivity and aging model with a first-order
propagation, a hold-out run through the adapter and a coverage check for the
noise parameters and for a chain that is nonlinear in its parameters.

## Decision

1. **New module `measurement.signal.instrument_chain_influence` (layer 5)**, standard
   library only, nothing in the existing chain modules changed:
   - `NoiseComponent`, `quantized_code_law`, `quantized_law_moments`,
     `quantized_log_likelihood`, `simulate_quantized_codes`, `noise_components`,
     `chain_quantized_code_laws` and `chain_quantized_log_likelihood`: the
     exact code law of `Q(mu + e)` for `e` a mixture of normal components with
     standard deviation `a + b |mu|` and shift `m`, its mean and variance, the
     log-likelihood and a simulator [EQ-MEAS-INST-010], derived here as the
     weighted sum of the homoscedastic bin masses of [EQ-MEAS-INST-001];
   - `PlayScan`, `hysteresis_loop`, `HysteresisLoop` and `KnownPathPlayStage`:
     the play of half-width `h` with its state and time carried along a scan,
     the ascending and descending branches and a stage that declares the path
     [EQ-MEAS-INST-011], derived here;
   - `InfluenceResponseStage`, `InfluenceLinearization` and
     `InfluencePropagation`: `y = g (1 + a (T - T0)) (1 + r t) x + c z + b`
     with its sensitivities and the first-order variance and record
     covariance, shared parameters included [EQ-MEAS-INST-012], derived here.
2. **New module `workflow.chain_holdout` (layer 7)**: `chain_holdout` (fit on
   one run through `LikelihoodAdapter`, standardized prediction errors and the
   Mahalanobis statistic of a second run with the predictive covariance
   `Gamma + J C J'`) [EQ-MEAS-INST-013] and `noise_parameter_coverage` (seeded
   coverage of the Laplace intervals of the chain and noise parameters)
   [EQ-MEAS-INST-014].
3. **A declared path is the condition for a play in the adapter.** The
   undeclared `HysteresisStage` is still refused by the adapters. A
   `KnownPathPlayStage` carries its half-width, its initial memory and
   optionally its reading times, and marks the stage path dependent; the base
   chain still demands `path_known = True` for a likelihood with a quantizer.
   The adapter does not check that the half-width does not depend on the
   parameters; the builder must keep it fixed.
4. **The mixture law uses the existing bin masses.** Each component is
   evaluated by `Quantizer.code_probabilities` and weighted, so one component
   or zero slope equals the homoscedastic path by construction; the
   independent evidence is the quadrature of the density and the simulation.
5. **A scan that is not ordered in time is refused**, in the operator, in the
   stage and in the loop constructor, because reordering a path changes a
   path-dependent output.

## Consequences

- Heteroscedastic noise parameters (`a`, `b`) are not inference variables of
  `NoiseInferenceProblem` (a white or cross-channel covariance only); the exact
  likelihood of a heteroscedastic quantized chain is available through
  `chain_quantized_log_likelihood`, and a fit of `a` and `b` from codes remains
  open, as do pressure dependence, loading and a stochastic aging rate.
- The first-order variance of the influence model needs small relative
  uncertainties; second-order terms and products of uncertainties are not
  included. Inputs are independent, and a correlation between `T` and `a` or
  `z` is not modelled.
- The hold-out standardized errors are exact only for a response affine in the
  parameters; for a nonlinear chain the Laplace covariance is a first-order
  approximation.
- The Laplace intervals of a short record are narrower than Student-t
  intervals; the coverage study reports the share and does not correct it.
- `noise_parameter_coverage` is slow for long records because the noise
  posterior uses a dense covariance: the tests use 16 readings.

## Verification evidence

`tests/test_measurement_instrument_chain_influence.py` (33 tests, about 12 s of
test time). No roadmap fixture carries these numbers, so no test name has an
`FX-` prefix; the oracles are recomputed in the test:

- Law of a quantized reading: bin probabilities equal Simpson integration of
  the density over each bin (largest difference 4.4e-13, five levels, two
  components with slope and shift); one component or zero slope equals
  `Quantizer.code_probabilities`, `reading_moments` and the base chain's
  log-likelihood (difference 0, bound 1e-12); total variance over components
  at 1e-12. Seeded simulation of 100000 readings: heteroscedastic (level 2.3,
  `a = 0.2`, `b = 0.15`) mean 2.29914 against 2.29805 (-0.56 standard errors),
  variance 0.381490 against 0.382740 (0.76); contaminated normal at level -1.4
  mean -1.38832 against -1.39031 (-0.63), variance 0.983155 against 0.991278
  (0.96); shifted mixture at 0.3 mean 0.395284 against 0.39913 (1.52), variance
  0.643869 against 0.63945 (-1.00).
- Play: gap exactly 0.5 = 2h at inputs 0 to 9.5 and `10 - x` above on the
  dyadic grid, up-branch exactly `x - h`; `h = 0.3` to relative 1e-15; exact
  equality with `Backlash(2h)` and `HysteresisStage(2h)` on 200 seeded inputs
  for `h = 0, 0.2, 0.75`; a scan cut in two equals the whole; unordered or
  repeated times refused.
- Influence model: formula at 1e-12, equality with `TemperatureResponseStage`
  and its standard uncertainty at 1e-12, every sensitivity against central
  differences at 1e-7, a closed-form temperature variance and downstream
  scaling at 1e-15, a seeded Monte Carlo of 100000 draws with all eight inputs
  uncertain: standard deviations 0.023336, 0.026498, 0.030635, 0.036720
  against 0.023329, 0.026437, 0.030486, 0.036670 (standardized -0.14, -1.04,
  -2.18, -0.62), means within 0.54 standard errors, correlation of samples 1
  and 4 0.3362 against 0.3337 (-0.87). The -2.18 is the largest departure of
  nine comparisons and is inside the 4.5 standard-error bound used.
- Hold-out: MAP of the play chain `(1.970276, 0.481405)` against the closed
  form (4e-12), residuals 1.2e-11, predictive standard deviations 1.8e-12,
  standardized errors 2.4e-11, `D^2 = 6.527047` against the Woodbury value
  (1e-10), `p = 0.5884`; the adapter's MAP and Laplace covariance equal the
  linear-Gaussian posterior at 1e-6. Over 100 seeded replications with the
  truth drawn from the prior: first standardized error mean -0.031 (standard
  error 0.100), variance 0.650 (0.142; 2.5 standard errors below one, with 800
  exploratory replications giving mean `D^2` 8.02 for 8 readings and per-reading
  second moments 0.93 to 1.07), `p > 0.05` in 90 % (standard error 2.2 %).
- Coverage at level 0.9 over 100 replications: noise parameters of
  `g q + b + N(0, s^2)` with 16 readings 0.86, 0.88 and 0.87 for `g`, `b` and
  `log s` (standard errors 3.5, 3.2 and 3.4 %), below the level by up to 1.3
  nominal standard errors; the bilinear chain `g (1 + a (T - 20)) q` at a fixed
  truth 0.93 and 0.91, with the truth from the prior 0.88 and 0.90.

References: [REF-JCGM-100-2008], [REF-JCGM-GUM-6-2020],
[REF-KAIPIO-SOMERSALO-2007].
