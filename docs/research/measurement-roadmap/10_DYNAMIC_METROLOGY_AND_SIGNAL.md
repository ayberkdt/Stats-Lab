# 10 — Dynamic measurement science, signal processing and uncertainty [P1]

## Motivation and scope

Sensors are dynamical systems, not instantaneous sources of truth. Build low-level signal kernels only where they are absent. Use the existing `stats.timeseries`, `numerics.linalg`, `inverse.filtering`, inverse deconvolution and AD.

The kernels move to the new layer-1 package `uncertis.signal` (01 B0), so that `measurement` (layer 5) can use them. The aerospace names remain as thin re-exports with bit-identical results.

Read:

- the PyDynamic package as described by Eichstädt et al. (R17; documentation at https://pydynamic.readthedocs.io/);
- the dynamic metrology papers: Monte Carlo for dynamic measurements (R18), LTI uncertainty (R125), IIR filtering (R126), deconvolution filters (R123) and GUM2DFT (R124).

Implement practical offline analysis, not a real-time hardware controller. Start with single-channel linear time-invariant (LTI) systems, then multichannel or stateful systems and irregular sampling. State explicitly:

- units and the amplitude convention;
- sample timing and filter phase;
- initial and boundary conditions;
- the valid frequency range.

## A. Sampling and spectral kernels

### A1. DFT

The DFT convention is `X_k = sum_n x_n exp(-2 pi i k n / N)`, with the inverse scaled by 1/N. Handle real FFT packing and the DC and Nyquist cases.

- Provide a direct O(N²) reference and a radix-2 FFT (Cooley and Tukey, R122) or an optional accelerated path, with a fallback for lengths that are not a power of two.
- Verify the inverse and Parseval (FX-10-DFT: for `1 + 3 cos(2 pi 5 n / N)` with N = 64, X_0 = 64 and X_5 = 96, Parseval residual 0).

### A2. Spectral density

- Frequencies in Hz versus rad/s.
- One-sided versus two-sided PSD, in units of quantity²/Hz (FX-10-PSD-WHITE: white noise of standard deviation 0.3 sampled at 100 Hz has one-sided level 0.0018 units²/Hz, which integrates to the variance 0.09).
- Window coherent gain and equivalent noise bandwidth (Harris, R119; FX-10-DFT: the periodic Hann window has coherent gain 0.5 and ENBW 1.5 bins), and window energy normalization.
- Welch PSD (R118), cross-PSD and coherence, with segment length, overlap and detrending. Label effective degrees-of-freedom approximations, and handle zero denominators.
- Multitaper estimates (Thomson, R176; Percival and Walden, R128) only after the baseline, with explicit normalization and a verified implementation.
- STFT with window and hop, and overlap-add reconstruction. Wavelets likewise only after the baseline.

### A3. Irregular sampling and aliasing

- For irregular data, use Lomb-Scargle (R120, R121) with a stated model and normalization, or direct time-domain fitting. Do not FFT irregular data as if it were uniform.
- The sampling theorem applies to bandlimited signals, and an anti-alias response is required.
- Demonstrate aliasing and spectral leakage. Do not promise arbitrary reconstruction.

## B. Instrument dynamics and system identification

### B1. Sensor models

The first-order sensor is `tau dz/dt + z = x`. Its exact zero-order-hold discrete form is

`z_{k+1} = exp(-dt/tau) z_k + (1 - exp(-dt/tau)) x_k`.

Distinguish the sample-indexing conventions, and use a stable `expm1` (FX-10-ZOH-FIRST-ORDER: tau = 0.5 and dt = 0.1 give a = 0.818731; after ten steps of a unit step the output is 0.864665, equal to the continuous response at 1 s).

Also provide:

- second-order systems, and exact state-space discretization where supported;
- impulse, step and frequency responses, delay and initial conditions.

### B2. Dynamic calibration and identification

- **Dynamic calibration** from step, impulse, sine-sweep or other known inputs, with uncertain reference and timing. Fit gain, time constant, damping, delay and their covariance using the existing inverse and errors-in-variables methods (05).
- **Identification models:** ARX, ARMAX, output-error and state-space, with rank, excitation and stability checks. Naive residual whitening is not evidence of causal structure.
- Check the nonlinear and hysteresis domain, and compare against held-out dynamic profiles.
- Adapters: `TransferFunction` and `StateSpaceSensor`, with simulation and covariance.

## C. Filtering and covariance

**FIR filters.** `y = H x`, with explicit boundary handling and delay, and covariance `H S_x H^T`.

- With uncertain taps, use the first-order joint Jacobian with respect to x and the taps, including cross-covariance, or a joint Monte Carlo. Link and Elster (R126) treat uncertain filter coefficients for IIR filters; R125 designs the FIR filter and evaluates its dynamic uncertainty for LTI systems.
- With independent coefficient and input errors, cross-product terms may matter. Compare the linearization with a full Monte Carlo, implemented memory-efficiently as in R18.

**IIR filters.** Use the state-space recursion of Link and Elster (R126), including:

- the initial covariance and cross-time correlation;
- coefficient uncertainty;
- pole and stability checks, and the transient.

Never stabilize a filter automatically.

**DFT covariance** (R124).

- Work in real-stacked coordinates `(Re, Im)` with the exact linear map.
- Amplitude and phase are nonlinear transforms with wrap and circular semantics. Phase is unidentifiable at near-zero amplitude.
- Never discard the Re/Im correlation.

**PSD and coherence uncertainty.** Use a justified estimator, or a block or bootstrap method. Do not assume independent bins when a window is used.

## D. Deconvolution and reconstruction

The observation model is `y = H x + e`. Naive inversion amplifies noise wherever the transfer function magnitude is small.

**Methods.**

- Existing Tikhonov, CGLS, LSQR and TV (Hansen, R127).
- Wiener filtering with declared signal and noise spectra.
- Bayesian reconstruction with covariance and prior.
- The deconvolution-filter design of Eichstädt et al. (R123).
- Handle an uncertain H jointly.

**Rules.**

- Keep regularization bias distinct from sampling covariance and posterior uncertainty.
- Choose regularization prospectively, using a discrepancy target in whitened units. Include model error only when justified.
- Report resolution and effective bandwidth.

**Outputs.** Return the reconstructed signal, full or structured covariance or credible bands, gain and phase diagnostics, the residual, the regularization parameter and failure flags. Make no reconstruction claim outside the measured bandwidth.

## E. Stability and noise characterization

**Overlapping Allan variance** (variance of frequency fluctuations: Allan, R116; definitions of the overlapping form in IEEE Std 1139-2022, R180; computation and confidence intervals in Riley, R32). For uniformly sampled rate-like data:

1. for m samples at `tau = m dt`, form moving averages of length m;
2. take differences separated by m;
3. `AVAR = 0.5 mean((avg_{k+m} - avg_k)²)` over the valid indices.

For white rate noise, AVAR(m) equals sigma²/m (FX-10-ALLAN-WHITE: 1, 0.25, 0.0625 and 0.015625 at m = 1, 4, 16 and 64).

- For phase-like data, use the correct second-difference formula.
- Distinguish overlapping from non-overlapping estimators, and the modified Allan and Hadamard variances, with sourced normalizations.
- Report sample count and effective degrees of freedom, confidence-interval assumptions, missing data and gaps, and trend effects.

**Mean of an autocorrelated record.** NIST TN 1900 E20 (R160, read) estimates the mean temperature of a thermal bath from 100 readings taken one minute apart.

- An ARMA(1,2) model fitted by exact Gaussian likelihood reproduces the published estimates: mean 50.1054 °C, phi = 0.8574, theta = -0.5114 and 0.3369 (FX-10-TN1900-E20: 0.8574, -0.5114, 0.3369).
- The standard uncertainty of the mean is 0.00095 °C, 3.3 times the naive s/sqrt(n) (FX-10-TN1900-E20: 0.000953, 3.29). The long-run-variance formula gives 0.00101 °C.
- The fixture code is independent of R's `arima`, which TN 1900 used. Its agreement to four decimals is the cross-implementation check that 17 asks for.

**Validation suites.** SP 1065 (R32, read) publishes two software-validation suites, both reproduced exactly in FX-10-SP1065-SUITES:

- the nine-point NBS data set;
- a 1000-point set generated by the prime-modulus congruential generator `n_{i+1} = 16807 n_i mod 2147483647` from seed 1234567890.

Seven estimators reproduce at averaging factors 1 and 2 on the NBS data and 1, 10 and 100 on the 1000-point set: non-overlapping, overlapping and modified Allan deviation, time deviation, non-overlapping and overlapping Hadamard deviation, and total deviation.

- At averaging factor 10 the 1000-point values are 0.09965736 (non-overlapping), 0.09159953 (overlapping) and 0.06172376 (modified) (FX-10-SP1065-SUITES: 0.09965736, 0.09159953, 0.06172376). An implementation that uses the wrong estimator fails at once.
- The suite starts with the seed itself as the first value.

These suites are the acceptance test for every frequency-stability routine, including the aerospace routines once they move to `signal`.

**Inertial sensors.** El-Sheimy, Hou and Niu (R117) map the slopes of the Allan deviation to quantization, angle random walk, bias instability, rate random walk and rate ramp. A slope is evidence, not a unique identification. Overlapping tau values are correlated.

Reuse the existing aerospace attitude Allan routine after it moves to `signal`, and check for duplication. Fit white noise, random walk and bias models with their uncertainty.

## F. Independent verification

- **Spectral kernels.**
  - Direct DFT versus FFT; inverse and Parseval; the bin of a sinusoid and the Nyquist bin (FX-10-DFT).
  - The PSD integral agrees with the variance under the chosen normalization (FX-10-PSD-WHITE), and white noise has an expected flat PSD across seeds.
  - An aliasing fixture.
  - Window scaling and STFT reconstruction.
  - Cross-spectrum phase for a known delay.
  - External SciPy fixtures, versioned.
  - Explicit tests for zero magnitude and phase, and for nonuniform time.
- **Dynamics and filters.**
  - Exact first-order step and exponential responses (FX-10-ZOH-FIRST-ORDER), and second-order analytical cases.
  - Discrete adjoint dot tests for convolution and exposure; initial-state effects.
  - FIR covariance against the dense matrix and Monte Carlo.
  - IIR covariance against the impulse matrix for small finite n, with correlated noise and uncertain taps.
  - DFT covariance against the real matrix.
  - PyDynamic parity (R17) on supported conventions, with a pinned version. The package has been archived without maintenance since May 2024 (latest release found 2.5.1), so it serves as a frozen development oracle, not a dependency. It is LGPLv3 with a GPLv3 module; do not copy its code without a licence review.
- **Deconvolution and noise.**
  - A manufactured pulse with noisy observations and a finer forward discretization; compare direct, regularized and oracle reconstructions.
  - Interval coverage over independent trials, with the regularization bias displayed; include ill-conditioned frequency zeros and failed recovery.
  - Allan slopes for white rate noise (FX-10-ALLAN-WHITE) and random walk against analytic expectations; gap flags.

Deliver:

- `DynamicMeasurementStudy`;
- frequency and time plots with uncertainty;
- source-aware covariance;
- a dynamic calibration example.

Record algorithmic complexity, the memory guard for large covariance, and the limitations of pure Python. Any performance claim for an optional backend is benchmarked on actual workloads.

**Sources:** R17, R18, R32, R116, R117, R118, R119, R120, R121, R122, R123, R124, R125, R126, R127, R128, R160, R176, R180.
