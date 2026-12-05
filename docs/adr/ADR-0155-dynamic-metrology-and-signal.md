# ADR-0155: Spectra, Allan-family stability and dynamic uncertainty

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

Work package 10 of the measurement roadmap asks for low-level signal kernels
where the library has none: a Fourier transform with a stated convention,
window constants, a power spectral density in physical units, the exact
discrete form of a first-order sensor, the frequency-stability estimators
that NIST SP 1065 validates, and the standard uncertainty of the mean of an
autocorrelated record (NIST TN 1900 example E20). The Allan routine that
exists is in `engineering.aerospace` (layer 7) and the ARMA code is in `stats.timeseries`
(layer 7); `measurement` is layer 5 and may not import either. The roadmap
text proposes a layer-1 `signal` package; that move is not part of this
change.

## Decision

1. **New module `measurement.signal.signal` (layer 5)**, standard library only:
   - `dft`, `idft`, `rfft`, `parseval_residual`: forward transform
     `X_k = sum x_n exp(-2 pi i k n / N)` without a scale factor, the inverse
     divided by `N`; a radix-2 FFT for powers of two, the direct sum with
     exact index reduction otherwise [EQ-MEAS-SIG-001];
   - `hann_window` (periodic by default) and `window_constants`: coherent
     gain, power gain and ENBW in bins [EQ-MEAS-SIG-002];
   - `welch_psd` and `SpectralDensity`: one-sided density in quantity
     squared per hertz, segment overlap, optional mean removal, degrees of
     freedom stated only without overlap [EQ-MEAS-SIG-003];
   - `zoh_first_order`, `first_order_step_response`,
     `continuous_first_order_step`: the exact zero-order-hold form with an
     `expm1` gain [EQ-MEAS-SIG-004]; `FirstOrderSensor` gains the
     `hold_gain` property and its `run` uses it, so there is one
     implementation of the sensor;
   - `stability_estimate` and `stability_suite`: non-overlapping,
     overlapping and modified Allan, time deviation, non-overlapping and
     overlapping Hadamard, and total deviation, all from the phase series
     [EQ-MEAS-SIG-005], [EQ-MEAS-SIG-006];
   - `arma_mean_fit`, `long_run_mean_uncertainty`: the exact Gaussian
     likelihood of ARMA(p, q) with the mean and the innovation variance
     profiled out, Nelder-Mead over the coefficients, and
     `u(mu) = sigma / sqrt(1' R^-1 1)` [EQ-MEAS-SIG-007],
     [EQ-MEAS-SIG-008].
2. **No import from `engineering.aerospace` or `stats.timeseries`.** The aerospace
   `overlapping_allan_deviation` stays where it is; `oavar` here is the same
   estimator on frequency data, and the two are not yet merged (see
   Consequences).
3. **The likelihood is evaluated in `O(n^2)`** by the Durbin-Levinson
   innovations of the Toeplitz covariance built from psi weights; a dense
   solve is used only in the tests as an independent check. Non-stationary
   or non-invertible coefficients are refused by a Schur-Cohn test, never
   projected back.
4. **The reported `u(mu)` is conditional.** It excludes the uncertainty of
   the ARMA coefficients and of the order; the result carries `aicc` so that
   the model-selection step can be recorded with it.

## Consequences

- Not started: Lomb-Scargle for irregular sampling, multitaper estimates,
  cross-spectra and coherence, STFT, second-order sensors and exact
  state-space discretization, dynamic calibration, FIR and IIR covariance,
  DFT covariance, deconvolution, effective degrees of freedom and confidence
  intervals for the Allan family, noise-type identification, and
  `DynamicMeasurementStudy`.
- The move of the kernels to a layer-1 `uncertis.signal` package and the
  thin aerospace re-exports are not done; until then `oavar` and the
  aerospace routine are two implementations of one formula, and the
  duplication should be removed when the package exists.
- `welch_psd` takes `O(L log L)` per segment for power-of-two segments and
  `O(L^2)` otherwise; in pure Python a 4096-point segment takes tens of
  milliseconds. No performance claim is made for any backend.
- The fit of `arma_mean_fit` depends on a simplex search from a default
  start; it reproduces the published coefficients for the E20 data but is
  not a general-purpose ARMA estimator (no multi-start, no standard errors
  of the coefficients).

## Verification evidence

- FX-10-DFT: `X_0 = 64`, `X_5 = X_59 = 96`, all other bins below 1e-12;
  Parseval residual 5.7e-14 against a sum of squares of 352; direct sum and
  FFT agree to 1e-12; periodic Hann coherent gain 0.5 and ENBW 1.5 bins to
  1e-12.
- FX-10-PSD-WHITE: 200 segments of 4096 points, `sigma = 0.3`, `fs = 100`,
  seeded; interior level within 5 Monte Carlo standard errors of 0.0018,
  integral within 1 % of 0.09, and the rectangular-window integral equal to
  the mean square to 1e-12.
- FX-10-ALLAN-WHITE: `sigma^2 / m` at `m = 1, 4, 16, 64` within 10 % on one
  seeded realisation of 65536 samples; a linear drift gives `d^2 m^2 / 2`
  exactly.
- FX-10-ZOH-FIRST-ORDER: `a = 0.8187307531`, `z_10 = 0.8646647168`, equal
  to the continuous response at 1 s, to the last stored digit.
- FX-10-SP1065-SUITES: all 35 printed deviations (seven estimators; NBS
  `m = 1, 2`; 1000-point set `m = 1, 10, 100`) agree to half a unit of the
  last printed digit; at `m = 10` the non-overlapping, overlapping and
  modified deviations are 0.0996574, 0.0915995 and 0.0617238; generator
  values 395529916, 1209410747, 633705974; mean 0.4897745 and sample
  standard deviation 0.2884664 of the 1000-point set.
- FX-10-TN1900-E20: mean 50.10535, `phi = 0.85743`, `theta = (-0.51143,
  0.33694)`, `sigma = 0.0017450`, `u(mu) = 0.00095294`, naive 0.00028988,
  ratio 3.2873, long-run 0.0010104; each within half a unit of the stored
  decimals; `u(mu)^2` equals `sigma^2 / (1' R^-1 1)` from a dense Cholesky
  solve to relative 1e-9.

## Amendment: spectral kernels, Allan intervals and second-order sensors

- Date: 2026-12-02

### Context

Several items listed as not started above are addressed by a second module,
`measurement.signal.spectral`, which leaves `measurement.signal.signal` unchanged and reuses
its `dft`, `idft`, `hann_window` and `stability_estimate`.

### Decision

1. **`lomb_scargle`** returns the periodogram of unevenly sampled data with the
   model stated: the classical form (sample mean removed once, Scargle's time
   offset so that the cosine and sine terms are orthogonal) or the floating
   mean (a constant fitted together with the sinusoid at every frequency).
   `power` is `Delta SS / 2` in squared data units, `fraction` is
   `Delta SS` over the sum of squares about the mean; on even sampling both
   equal `|X_k|^2 / N`. Degenerate frequencies return `nan` [EQ-MEAS-SIG-009].
2. **`cross_spectrum`** gives the cross-PSD `E[conj(X) Y]`, the two PSDs, the
   magnitude-squared coherence and the phase `arg(Y / X)` by Welch averaging;
   coherence is `nan` for fewer than two segments or a zero denominator, and
   its upward bias `1 / K` for independent noise is documented
   [EQ-MEAS-SIG-010].
3. **`stft`** returns the one-sided frames with the window and hop stored,
   `frame_energy` (Parseval per frame) and `reconstruct` (overlap-add, `nan`
   where the window sum is zero) [EQ-MEAS-SIG-011].
4. **`multitaper_psd`** uses orthonormal *sine* tapers with equal weights. The
   Slepian (DPSS) tapers are not implemented, so no bandwidth or adaptive
   weighting is claimed and `2 K` degrees of freedom is a nominal label
   [EQ-MEAS-SIG-012].
5. **`allan_edf`, `allan_confidence_interval`, `allan_deviation_interval`**
   implement the chi-square interval of NIST SP 1065 equations (44) and (45)
   with the overlapping Allan degrees of freedom of its Table 5 (the simple
   empirical forms; the handbook says Greenhall's fuller algorithm supersedes
   them, and that is not implemented) [EQ-MEAS-SIG-013].
6. **`identify_noise_lag1`** is the lag-1 autocorrelation identification of
   SP 1065 Figure 21 (`delta = r1 / (1 + r1)`, `p = -2 (delta + d)`), not a
   fit to the slope of the log Allan deviation. The unrounded `p` is kept
   with the rounded exponent [EQ-MEAS-SIG-014].
7. **`SecondOrderSensor`** gives the exact step response in the underdamped,
   critical and overdamped regimes, the frequency response, the overshoot,
   the steady-state dynamic error of a sinusoid (`SinusoidDynamicError`) and
   the exact zero-order-hold discretization through the exponential of the
   augmented matrix (`ZohSecondOrder`) [EQ-MEAS-SIG-015] to
   [EQ-MEAS-SIG-017].

### Consequences

- Still not started: dynamic calibration and identification, FIR and IIR
  covariance, DFT covariance, deconvolution, DPSS tapers, Greenhall's degrees
  of freedom, intervals for the modified, Hadamard and total deviations,
  gap handling, and `DynamicMeasurementStudy`.
- The Table 5 degrees of freedom are approximations; the interval assumes a
  single dominant noise type and data free of drift, outliers and gaps.
- Coherence from few segments is biased upward, and a Lomb-Scargle power is a
  squared amplitude, not a density.
- `lomb_scargle` costs `O(N F)` for `N` samples and `F` frequencies; the
  Welch-type routines cost one transform per segment. No performance claim is
  made for any backend.
- REF entries for Lomb, Scargle, Thomson and Percival-Walden record that only
  abstracts (Lomb: not read) were consulted; the Table 5 and Figure 21
  material was read from the printed handbook in this work.

### Verification evidence

- FX-10-DFT: the Lomb-Scargle power at bin 5 of `1 + 3 cos(2 pi 5 n / 64)` is
  144.0000 (`96^2 / 64`) in both models with fraction 1 to 1e-12; rectangular
  STFT frames give `X_0 = 64` and `X_5 = 96` to 1e-9.
- Even sampling: both Lomb-Scargle models equal `|X_k|^2 / N` to relative
  1e-11 for 24 frequencies of 50 samples.
- Coherence: identical records give 1 to 1e-12 and a cross-PSD equal to the
  Welch PSD; the phase of a 3-sample delay at bin 5 of 64 equals
  `-2 pi 5 3 / 64` to 1e-12; for independent noise, 32 segments of 128, the
  mean over 63 bins is 0.03117 against `1 / 32 = 0.03125` with a Monte Carlo
  standard error of 0.00385.
- STFT: per-frame Parseval to 1e-11 relative, frame energies sum to
  `1.5 sum x^2` (Hann, hop `L / 4`) to 1e-12, overlap-add reconstruction to
  1e-11 for all samples except the first.
- Multitaper: sine tapers orthonormal to 1e-12; the white-noise level over 60
  seeded records is within 4 standard errors of `2 sigma^2 / fs = 0.0018`.
- FX-10-SP1065-SUITES: overlapping deviation at `m = 10` is 0.09159953 (half a
  unit of the last digit); lag-1 identification gives `alpha = 0` (white FM),
  W FM `edf = 146.177`, one-sigma interval 0.086681 to 0.097463. The
  chi-square limits equal those from elementary quantiles for 2 and 4 degrees
  of freedom (1e-9), and each Table 5 formula is recomputed at `N = 1001`,
  `m = 1` and 10 to 1e-12. For white FM the variance of the overlapping
  Allan variance is within 4 standard errors of `2 mean^2 / edf` for `m = 1`
  (-1.8 standard errors) and `m = 4` (-0.7).
- Lag-1 identification of seeded white FM, random walk FM and white PM gives
  `alpha = 0`, -2 (one difference) and 2.
- Second-order sensor: the overshoot, the final value, the differential
  equation by central differences in the three regimes, continuity at
  `zeta = 1 -+ 1e-6` (5e-6), the response at `wn` and at DC (1e-12), the
  amplitude and phase of a 4th-order Runge-Kutta integration (1e-5), and the
  exact zero-order-hold samples against the closed-form step (1e-12).
