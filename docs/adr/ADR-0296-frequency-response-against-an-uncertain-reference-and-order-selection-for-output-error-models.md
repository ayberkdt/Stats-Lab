# ADR-0296: Frequency response against an uncertain reference and order selection for output-error models

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.dynamics.dynamic_calibration` calibrates a second-order sensor from a step
response or from gain and phase, `measurement.dynamics.timing_calibration` and
`measurement.dynamics.sine_fit_frequency` fit sines, and `measurement.dynamics.armax` fits
output-error models of given orders. Two cases were open. When a device is
calibrated against a reference sensor recorded at the same time, the
reference is itself a measurement: its record carries noise correlated with
the device's, and its calibration certificate gives a gain and a phase with a
covariance. The ratio of the two fitted amplitudes then needs the covariance
of its magnitude and phase and the bias of the magnitude that a ratio of noisy
amplitudes has. And the orders of an output-error model were left to the
caller, although `measurement.dynamics.model_order` selects them for ARX and ARMAX.

No source was read for this change. The criteria AIC, AICc (Hurvich and Tsai)
and BIC and the likelihood-ratio limit behind their selection rates are
classical and were not read: they are labelled so in the module and the
equation records and checked by recomputation, not by a source. The ratio of
complex amplitudes, its Jacobian and Hessian, the covariance of two
simultaneous sine fits, the noise floor for noise-free records and the
selection-frequency report are derived here and checked by independent
routes.

## Decision

1. **A new module `measurement.reference_response`** (layer 5, standard
   library only) that imports `measurement.dynamics.timing_calibration` and
   `measurement.dynamics.dynamic_calibration` helpers without changing them.
   - `reference_response`, `ReferenceResponse`: the response `H = G z_y /
     z_r` of a device against a reference with response `G = g e^(i gamma)`
     from complex amplitudes `z = p + i q` and a `4 x 4` covariance of the
     four coefficients, with the `2 x 6` Jacobian of magnitude and phase,
     the covariance split into the part of the fits and the part of the
     calibration, the Hessians and the second-order bias of the magnitude
     and phase [EQ-MEAS-SIG-130], [EQ-MEAS-SIG-131];
   - `sine_reference_response`, `SineReferenceResponse`: the same from two
     sampled records fitted at a known frequency, with the covariance of the
     coefficients built from the two noise standard deviations and their
     correlation (given or estimated from the residuals) [EQ-MEAS-SIG-132];
   - `known_reference_response`, `KnownReferenceResponse`: the response
     against a reference amplitude known exactly, by complex division and the
     delta method, which is the limit of the first for a reference of zero
     uncertainty [EQ-MEAS-SIG-132].
2. **A new module `measurement.dynamics.output_error_order`** (layer 5) that fits every
   `(nb, nf)` of a grid by `measurement.dynamics.armax.output_error_fit` on a common
   sample.
   - `output_error_criteria`, `OutputErrorCriteria`: AIC, AICc and BIC from
     a sum of squares, with a floor for noise-free records [EQ-MEAS-SIG-133];
   - `select_output_error_order`, `OutputErrorCandidate`,
     `OutputErrorOrderSelection`: the grid search with the refused fits listed
     in `failures` [EQ-MEAS-SIG-133];
   - `asymptotic_overfit_probability`, `selection_frequencies`,
     `SelectionFrequency`: the asymptotic probability that AIC or BIC
     prefers a larger true model and the observed frequencies of the selected
     orders with their Monte Carlo standard errors [EQ-MEAS-SIG-134].
3. **The expansions are local.** The covariance of the response is first
   order and the bias second order in the amplitude errors; the next term of
   the variance and the bias of the phase beyond order `s^2` are not derived.
   The frequency is taken as known. A frequency fitted from the same data adds
   a covariance that is not propagated.
4. **Noise-free records need a floor.** The sum of squares is replaced by
   `max(RSS, n r^2 mean(y^2))` with the resolution `r = 1e-8` by default, so
   that candidates that contain the system tie and the penalty selects the
   smallest. `resolution = 0` removes the floor.
5. **No change to existing modules.** The names are exported from
   `uncertis.measurement`; the criteria carry the prefix `output_error_` so
   that they do not collide with `InformationCriteria` of
   `measurement.calibration.calibration_models`.

## Consequences

- The reference record adds variance that the known-reference formula leaves
  out: for the test amplitudes the standard uncertainty of the magnitude is
  `0.1350` with an uncertain reference against `0.1005` for an exact one
  (variances `0.0182305` and `0.0101031`), and the calibration of the
  reference alone contributes `2.98e-4` to the variance of the magnitude.
- The magnitude of a ratio of noisy amplitudes is biased upward by the
  second-order term even when both estimators are unbiased: `1.25 s^2` for a
  ratio of 2 to 1 with isotropic errors of standard deviation `s`, and it is
  lowered by `rho s^2` when the two real parts are correlated with
  correlation `rho`. At a standard deviation of 8 % of the reference
  amplitude it is `6.4` Monte Carlo standard errors (40000 samples) and the
  first-order variance is already `3.1 %` low.
- Order selection by information criteria finds the true orders of a
  noise-free record only with the floor: without it the same records select
  `(3, 1)` and `(2, 2)` for two of three systems because rounding-level sums
  of squares rank the exact candidates.
- AIC overfits with the probability of its asymptotic limit and BIC much less:
  in 300 records of an OE(2, 1) system (`n = 100`, noise `0.4`) AIC, AICc and
  BIC select the true orders in 73.3 %, 76.0 % and 88.3 %, and 200 of the 2700
  fits were refused (7.4 %), so the selection is among the candidates that
  converge.
- State-space and Box-Jenkins identification, a delay search, a frequency
  fitted jointly with the response, several simultaneous frequencies and a
  test of the selected model are not provided.

## Verification evidence

`tests/test_reference_response_oe_order.py` (no roadmap fixture; oracles
recomputed in the tests; 20 tests, about 18 s):

- Response: the analytic Jacobian equals central differences of a
  complex-arithmetic map to `5.0e-11`, the Hessians equal second differences
  to `2.4e-8`, the covariance equals `J S J'` to `1e-8` relative; the hand
  case `z_y = 2`, `z_r = 1` gives the variances `5 s^2` and `1.25 s^2`, the
  correlated variance `(5 - 4 rho) s^2`, the calibration share `(M / g)^2
  u_g^2` and the bias `1.25 s^2` (`(1.25 - rho) s^2` when correlated), all at
  relative `1e-12`; with a reference of zero uncertainty the covariance,
  magnitude, phase and bias equal the known-reference division route to
  `4.4e-16`, `2.2e-16`, `0` and `1.1e-16`, also for a nominal calibration
  `(1.05, 0.2)` against the reference amplitude `z_r / G` (`4.4e-16`).
- Simulation: 40000 sampled parameter vectors give the sampled minus
  predicted bias of the magnitude `-8.2e-4` (`-0.97` standard errors; the
  prediction `5.35e-3` is `6.4` standard errors), of the phase `-4.8e-5`
  (`-0.09`); at half the error the variance ratios of magnitude and phase are
  `0.9889` and `1.0077` (limit `0.0283`) and the correlation differs by
  `-9.7e-3` (limit `0.02`); 600 seeded record pairs with correlated noise give
  coefficient variance ratios `0.995`, `1.079`, `1.050`, `1.062` (limit
  `0.231`), a coefficient correlation `0.5966` against `0.6`, response
  variance ratios `1.066` and `1.037`; noise-free records return the gain to
  `0` and the phase to `3.3e-16`.
- Criteria: `AIC`, `AICc` and `BIC` for `RSS = 3.7`, `n = 120`, `p = 5` are
  `-407.499`, `-406.756` and `-393.562`, equal to the recomputed formulas at
  `1e-12`; candidate sums of squares equal those of an independently coded
  simulation (relative `0`) on `98` samples; for three noise-free systems
  all three criteria select the true orders, with parameters equal to the
  true ones to `2.8e-17`.
- Rates: `P(chi2_1 > 2) = 0.157299`, `P(chi2_1 > ln 100) = 0.0318757`,
  `P(chi2_2 > 4) = e^-2` equal `erfc` and `exp` forms at `1e-12`; 40 seeded
  records give AIC and BIC overfit frequencies `0.275` (`+2.04` standard
  errors) and `0.025` (`-0.25`) with BIC preferring the larger model only
  where AIC does; an offline study of 300 records gives the frequencies above
  and the pairwise rates `0.163` and `0.037` (numerator) and `0.189` and
  `0.051` (denominator).
