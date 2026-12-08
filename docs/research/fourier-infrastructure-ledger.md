# Fourier Infrastructure Research Ledger

Date: 2026-12-08. State of the code: the tree before
`uncertis.numerics.transforms` existed. Entries that name `_fft_pow2` and
`_dft_direct` describe that state; what changed afterwards is recorded in
[ADR-0510](../adr/ADR-0510-discrete-fourier-transforms-of-any-length.md) and
in the section "State after ADR-0511 to ADR-0513" below. The entries
themselves were not rewritten.

This ledger lists the functions of the library that compute a discrete
Fourier transform, evaluate a Fourier sum by hand, or work with a structure
that a transform diagonalises (circulant and Toeplitz matrices, stationary
covariances, convolutions, autocovariances, harmonic analysis on a uniform
grid). It is the inventory that decides where a fast transform belongs and,
as often, where it does not. The sources read for the algorithms are in
[`fourier-literature-review.md`](fourier-literature-review.md).

## What an entry records

Each entry has the function's qualified name, its file, how much of the code
was read for the entry, and ten points:

1. Formulation: what is computed, with its sign and scale convention.
2. Time: the cost as the code is written.
3. Memory: the storage as the code is written.
4. Stability: what the code does about rounding, scale and bad input.
5. Evidence: the tests that exist and of what kind (closed form, independent
   oracle, cross-check, property, refusal).
6. Fourier route: the transform-based alternative, if there is one.
7. Appropriate: `yes`, `conditional`, `no` or `not applicable`, with the
   reason.
8. Difficulty of the change.
9. Consumers: callers inside `src/uncertis` and where the name is exported.
10. Assumption changes: what a transform-based route would change in the
    mathematics or in the numbers returned.

Points 6 to 8 are judgements made from reading the code. They are not
measurements: no timing was taken for this ledger, and an entry that says a
route "pays for long records" states an operation count, not a speed.

## How it was compiled

Every entry was written from the source file named in it. The `Read:` line
says whether the function was read in full or in part, and names what was
not read; 112 entries are full reads and 40 are partial. Where an entry
relies on a docstring rather than on the body it says so. Test evidence was
taken from the test files named; some entries state that the kind of
evidence was not inspected, and for those only the existence of the test
file is claimed.

The seven files named at the outset as carrying Fourier-related code all
exist at these paths:
`measurement/signal/signal.py`, `measurement/signal/spectral.py`,
`measurement/dynamics/deconvolution_regularized.py`,
`measurement/inference/structured_covariance.py`, `uq/sensitivity/fast.py`,
`inverse/identification/heat_flux.py` and
`measurement/design/information/frequency.py` (all under `src/uncertis`).

Known gaps of this inventory:

- `measurement/design/metrology/joint_calibration.py` has one entry
  (`lagged_modal_information_spectral`); its other uses of complex
  exponentials were not catalogued.
- Importance-weight effective sample sizes (particle filters, sequential
  Monte Carlo, off-policy estimators) were left out: they involve no
  autocorrelation.
- `measurement/dynamics/timing_transient.py`, `armax.py`,
  `timing_calibration.py`, `dynamic_calibration.py` and `tv_reconstruction.py`
  were read only in the functions listed.

## Summary

152 entries: 11 `yes`, 62 `conditional`, 78 `no`, 1 `not applicable`.

Where a fast transform is the right tool:

- The transform core itself (`measurement.signal.dft`, `idft`, and through
  them every spectral estimator of `measurement.signal` and the frequency
  routes of `measurement.dynamics`). Before `uncertis.numerics.transforms`,
  every length that is not a power of two took the `N^2` sum.
- Operator interfaces (`LinearOperator`, `OperatorBase`, `CallbackOperator`):
  they are the place where a circulant or convolution operator with a
  transform-based product would plug in without changing a solver.
- Uniform-grid evaluations that are already a transform under another name:
  the lag grid of `estimate_delay` and the grid quadrature of
  `asymptotic_information`.

Two of the eleven `yes` verdicts do not ask for a change:
`frequency_grid` only generates the points of a shifted transform grid and
is right as it is, and `HeatEquation1D` already has a sine-mode description.

Where it is conditional: the long tail of functions whose present cost is
`n^2` but whose results are compensated sums or exact direct solves
(`SymmetricToeplitz.apply`, the autocovariance in the MCMC effective sample
size, the harmonic sums of the Fourier amplitude sensitivity test, the kernel
density sums, the block-Toeplitz heat-flux operator). A transform changes
the rounding of every one of them, several are covered by tests that pin
values closely, and for most the transform pays only for record lengths
larger than the ones the tests and examples use.

Where it is not appropriate: direct solves that must stay exact (Levinson
recursion), irregularly sampled data (Lomb-Scargle), closed-form spectra,
dense Gaussian-process algebra on scattered points, finite-difference
operators, and time-domain recursions.

Findings that correct an expectation:

- There is no periodogram, spectral-density estimator or Whittle likelihood
  under `stats/timeseries`.
- There is no characteristic-function inversion by a transform
  (Gil-Pelaez, Davies) in the library; the KPSS tail uses Imhof quadrature.
- There is no transform-based differentiation outside
  `measurement/dynamics/timing_uncertainty.py`.
- The heat-flux operator `SlabFluxOperator` is block Toeplitz only for
  `sample_every = 1`.

## State after ADR-0511 to ADR-0513

Three records acted on this inventory. What follows names the entries they
touch; every other entry describes the code as it still is.

- The transform core (`measurement.signal.signal.dft`, `idft`, `rfft`):
  `"auto"` is the planned kernel of `uncertis.numerics.transforms` at every
  length that is not a power of two
  ([ADR-0513](../adr/ADR-0513-fast-kernels-behind-the-signal-transforms-and-the-toeplitz-product.md)).
  The twenty call sites listed under "Consumers" in those entries follow,
  with no change of their own code. The change of their results was
  measured and is tabulated in that record.
- `SymmetricToeplitz.apply`: the product is that of
  `numerics.transforms.ToeplitzOperator` (same record). Point 10 of its
  entry expected a change at the `1e-16` level; the measured one is at most
  `7.1e-16` of the largest entry at orders 100 to 2000, and none at order 8,
  where the defining sum still runs. `solve` and `log_det` are unchanged.
- The operator interfaces: `CirculantOperator` and `ToeplitzOperator` are
  operators of `numerics.linalg`
  ([ADR-0512](../adr/ADR-0512-circulant-and-toeplitz-operators-and-a-circulant-covariance.md)).
- Convolution and correlation kernels exist
  ([ADR-0511](../adr/ADR-0511-convolution-and-correlation-of-finite-sequences.md));
  no function of this inventory was moved to them. The autocovariances of
  `stats.timeseries` and of the effective-sample-size estimators, the
  harmonic sums of the Fourier amplitude sensitivity test, the kernel
  density sums, the psi-weight autocovariance of the ARMA likelihood, the
  block-Toeplitz heat-flux operator and `Convolution1DOperator` keep their
  loops.

## Signal analysis (`measurement/signal`)


### `uncertis.measurement.signal.signal.dft`
- Path: `src/uncertis/measurement/signal/signal.py`
- Read: full (together with the private helpers `_fft_pow2` and `_dft_direct`)
1. Formulation: Computes X_k = sum_n x_n exp(-2 pi i k n / N) for complex input, forward sign negative, no scale factor, two-sided (all N bins). The `method` argument selects `"direct"`, `"fft"` or `"auto"`.
2. Time: Power-of-two length: radix-2 decimation-in-time, N log N (bit-reversal permutation by string formatting plus log2 N butterfly stages). Any other length: N^2 through `_dft_direct`, a double loop of N sums of N products with exact reduction of the index (k j) mod N. `method="fft"` on a non-power-of-two length raises `ValueError`; `method="auto"` silently takes the direct sum.
3. Memory: O(N); the data list, the output tuple and a table of N (direct) or N/2 (radix-2) complex twiddle factors. No N x N matrix is built.
4. Stability: Twiddle factors come from `cmath.exp` of the exact angle, with no recurrence; the direct path accumulates with the built-in `sum` (plain left-to-right), the radix-2 path with butterflies in place. Input is converted to complex and refused if empty or non-finite. Error growth of either path is not analysed in the code.
5. Evidence: `tests/test_measurement_signal.py` (closed form: bins of a 64-sample cosine plus constant; independent oracle: length-12 transform against the defining sum written with `math.cos`/`math.sin`; cross-check: `method="direct"` against `method="fft"` at N = 64; round trip `idft(dft(x))` at N = 64, 12, 7; refusal of `method="fft"` at N = 3 and of empty input; property: Parseval residual). `tests/test_assurance_eigen_scale.py` (scale invariance of the Parseval residual with a deliberately wrong spectrum as a negative control). `tests/test_measurement_spectral.py` (used as the oracle for the Lomb-Scargle power on even sampling). No test asserts which branch is taken for a given length.
6. Fourier route: A general-length FFT (mixed radix, Bluestein/chirp-z for large prime factors) would replace the direct branch for every non-power-of-two length; the radix-2 branch is already N log N. A real-input path is a separate matter (see `rfft`).
7. Appropriate: yes. It is the single transform core that all spectral code in the package calls, and the N^2 branch is the only one for which a faster route exists.
8. Difficulty: medium. The signature and the sign and scale convention are fixed by the public contract and by tests, and any new route has to agree with the direct sum to rounding level.
9. Consumers: Called with the default `method` by `rfft`, `parseval_residual` (through `_parseval_scaled`), `welch_psd`, `idft`; by `cross_spectrum`, `stft`, `multitaper_psd` in `signal/spectral.py`; by `slepian_multitaper_psd` in `signal/multitaper.py`; by `_eigencoefficients` in `signal/multitaper_line_jackknife.py`; by `adaptive_multitaper_psd` in `signal/spectral_adaptive.py`; by `wiener_deconvolution` in `dynamics/deconvolution_regularized.py`; by `_coefficients` in `dynamics/timing_transient.py`; by `_spectrum` in `dynamics/timing_uncertainty.py`. Exported from `uncertis.measurement` (re-export in `measurement/__init__.py`); `measurement/signal/__init__.py` exports nothing.
10. Assumption changes: A different algorithm changes the rounding pattern at the 1e-16 relative level, so outputs that are bit-exact today for non-power-of-two lengths would change in the last digits. The meaning of `method` would have to be defined for the new route (for example whether `"fft"` keeps refusing non-power-of-two lengths). The mathematical definition (periodic, unnormalised forward) does not change.

### `uncertis.measurement.signal.signal.idft`
- Path: `src/uncertis/measurement/signal/signal.py`
- Read: full
1. Formulation: x_n = (1/N) sum_k X_k exp(+2 pi i k n / N), computed as the conjugate of the forward transform of the conjugated spectrum, divided by N.
2. Time: Same as `dft` with the same `method` forwarded: N log N for a power-of-two length, N^2 otherwise.
3. Memory: O(N); a conjugated copy and the output tuple.
4. Stability: Inherits `dft`; one division by N per element, no further guard.
5. Evidence: `tests/test_measurement_signal.py` (round trip `idft(dft(x))` at N = 64, 12 and 7, error below 1e-12).
6. Fourier route: none beyond the one chosen for `dft`; it is a call into `dft`.
7. Appropriate: yes. It already delegates to the transform core.
8. Difficulty: low. No code of its own to change.
9. Consumers: `ShortTimeFourier.reconstruct` in `signal/spectral.py`; `wiener_deconvolution` and `WienerDeconvolution.bias_at` in `dynamics/deconvolution_regularized.py`; `spectral_derivative` and `periodic_shift` in `dynamics/timing_uncertainty.py`. Exported from `uncertis.measurement`.
10. Assumption changes: none beyond those of `dft`.

### `uncertis.measurement.signal.signal.rfft`
- Path: `src/uncertis/measurement/signal/signal.py`
- Read: full
1. Formulation: The N//2 + 1 non-negative-frequency bins of the unnormalised forward transform of a real signal, obtained by computing the full complex transform and slicing.
2. Time: Same as `dft` on the full length N (N log N for powers of two, N^2 otherwise); the slice discards half of the result.
3. Memory: O(N); the full complex spectrum is held before slicing.
4. Stability: Inherits `dft`; input must be finite real (checked by `_floats`).
5. Evidence: `tests/test_measurement_signal.py` (length 33 and a real DC and Nyquist bin for a 64-sample signal, property check only). `tests/test_numerics_transforms.py` and `tests/test_numerics_transforms_lengths.py` contain an `rfft` of the separate `uncertis.numerics.transforms` package, not of this function.
6. Fourier route: A real-input FFT (half-length complex transform with a post-processing step, or a packed real transform) would roughly halve the work for even lengths; general-length FFT as for `dft`.
7. Appropriate: conditional. It is useful if callers with real data (`stft`, `welch_psd`, `cross_spectrum`) are moved to it, but the function itself has no consumer inside `src/uncertis`.
8. Difficulty: low. The behaviour is a slice of `dft`; a real transform must reproduce the same first N//2 + 1 bins.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: none mathematically; the last digits of the bins may differ from the sliced complex transform.

### `uncertis.measurement.signal.signal.parseval_residual`
- Path: `src/uncertis/measurement/signal/signal.py`
- Read: full (with `_parseval_scaled`)
1. Formulation: sum |x_n|^2 minus (1/N) sum |X_k|^2 for a real signal, with X the unnormalised forward transform; the signal is first multiplied by the exact power of two that brings its largest magnitude into [1/2, 1) and the residual multiplied back.
2. Time: One `dft` of length N (N log N for powers of two, N^2 otherwise) plus O(N) sums.
3. Memory: O(N).
4. Stability: Exact power-of-two scaling prevents overflow and underflow of the squared quantities; an energy that is not a finite normal double is refused; the sums use the built-in `sum`, not compensated summation.
5. Evidence: `tests/test_measurement_signal.py` (property: residual below 1e-12 times the energy for a 64-sample record); `tests/test_assurance_eigen_scale.py` (scale invariance over a range of amplitudes from 1e-300 to 1e300, refusal of non-finite input and zero energy, negative control with a doubled bin).
6. Fourier route: general-length FFT through `dft`; no change of its own.
7. Appropriate: yes. It is a diagnostic that already calls the transform core.
8. Difficulty: low. Only the transform call is involved.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: the residual is a rounding-level quantity, so a different transform changes its value (not its expected size); tests that bound it would need the same tolerance logic.

### `uncertis.measurement.signal.signal.welch_psd`
- Path: `src/uncertis/measurement/signal/signal.py`
- Read: full
1. Formulation: One-sided power spectral density by Welch's average of modified periodograms: per segment |X_k|^2 / (fs sum w^2), interior bins (1 <= k <= (L-1)//2) doubled, mean over segments; segments of length L start every L - overlap samples, no padding, periodic (rectangular by default) window, optional per-segment mean removal; bins at k fs / L, k = 0..L//2.
2. Time: K segments, each one `dft` of length L: K L log L if L is a power of two, K L^2 otherwise. The default L is the whole record, so a record of non-power-of-two length N costs one direct transform of length N.
3. Memory: O(N) for the record plus O(L) per segment and L//2 + 1 accumulator bins; no dense matrix.
4. Stability: Records whose peak lies outside [1e-100, 1e100] are scaled by an exact power of two and the density scaled back; overflow and sub-normal results are refused; accumulation over segments uses plain float addition; the docstring states that without detrending a large offset degrades the non-DC bins.
5. Evidence: `tests/test_measurement_signal.py` (closed form: white-noise level and variance, Hann-window level, Parseval-type power of a sine, segment count and degrees of freedom); `tests/test_assurance_measurement_scale.py` (scale invariance and refusals); `tests/test_measurement_noise_models.py` (statistical agreement, in frequency bands, with closed-form noise-model densities); `tests/test_measurement_spectral.py` (agreement with `cross_spectrum` of a signal with itself at equal settings); `tests/test_structural_modal_measurement_lab.py` (the integral of the density equals the mean square of a simulated record, a Parseval-type property).
6. Fourier route: general-length FFT through `dft`; a real-input FFT would halve the per-segment work; no FFT convolution or correlation is involved. Segment length is the user's choice, so any padding to a faster length would be a new option rather than an internal change.
7. Appropriate: conditional. Yes for long records or many segments with a non-power-of-two length; for short segments the direct sum is adequate.
8. Difficulty: low. The only transform call is inside the segment loop and its result is consumed bin by bin.
9. Consumers: none found inside `src/uncertis` apart from the re-export (mentioned in docstrings of `signal/noise_models.py` and `signal/spectral.py`); exported from `uncertis.measurement`.
10. Assumption changes: none in the definition (no padding is introduced by a general-length FFT); the method selector is not exposed by `welch_psd`, so its meaning does not change; rounding at the 1e-16 level changes for non-power-of-two segment lengths.

### `uncertis.measurement.signal.signal.arma_mean_fit`
- Path: `src/uncertis/measurement/signal/signal.py`
- Read: full (with `_arma_gamma`, `_levinson_forms`, `_stable`)
1. Formulation: Exact Gaussian likelihood of a record under an ARMA(p, q) model whose covariance is the Toeplitz matrix R built from the autocovariances gamma(h) = sum_j psi_j psi_(j+h) of the psi weights; the quadratic forms with R^-1 and the log determinant come from the Durbin-Levinson recursion; the objective is minimised by Nelder-Mead. This is a correlation over lags and a Toeplitz solve, not a transform.
2. Time: Per objective evaluation, autocovariances for n lags from up to 20000 psi weights cost O(n times the number of weights) by direct sum and the Levinson recursion costs O(n^2); the number of evaluations is up to `max_evaluations` (default 5000).
3. Memory: O(n) vectors; no dense n x n Toeplitz matrix is built.
4. Stability: Stationarity and invertibility are tested by the step-down recursion before each evaluation; a non-positive prediction variance returns "invalid"; the psi series stops when its tail is below 1e-18 or is refused after 20000 terms; sums use plain `sum`.
5. Evidence: `tests/test_measurement_signal.py` (published-example estimates for a measurement record, an independent dense solve of the Toeplitz system for the mean variance, the closed-form long-run formula, the order-zero case against independent readings, refusals).
6. Fourier route: the autocovariance sum over psi weights is a correlation that an FFT correlation could evaluate in N log N for long weight series; the Levinson recursion is not a Fourier computation. A circulant or Whittle approximation would be a different estimator, not a faster route to the same one.
7. Appropriate: no for the exact-likelihood path as implemented, because the Levinson recursion dominates and the weight series is short for typical models; exactness matters more than speed here.
8. Difficulty: medium. Replacing the lag sum is easy, but the objective sits inside an optimiser with refusal logic tied to its values.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: an FFT correlation of the psi weights would pad with zeros (no periodic wrap) and change the autocovariances at the 1e-16 level; the optimiser path could then differ in its final digits.


### `uncertis.measurement.signal.spectral.lomb_scargle`
- Path: `src/uncertis/measurement/signal/spectral.py`
- Read: full (with `_classical_reduction` and `_floating_reduction`)
1. Formulation: Least-squares sinusoid periodogram of unevenly sampled data at user-chosen trial frequencies f (hertz, omega = 2 pi f): either the classical Lomb model with the phase offset tau from tan 2 omega tau = sum sin 2 omega t / sum cos 2 omega t, or a floating-mean fit of c0 + a cos omega t + b sin omega t by normal equations; power = (reduction of the sum of squares) / 2 on mean-removed data. No transform and no sign convention is involved; the result is not a density.
2. Time: O(N F) for N samples and F frequencies; every frequency makes one or two passes over all samples with `math.sin` and `math.cos` evaluated in the loop. There is no N log N branch.
3. Memory: O(N + F); no dense matrix.
4. Stability: Degenerate frequencies (vanishing sums of squares of the basis functions, or a determinant below 1e-10 times the product of the diagonal terms in the floating-mean case) return `nan` instead of a value; sums are plain float accumulation; the data are mean-removed first.
5. Evidence: `tests/test_measurement_spectral.py` (independent oracle: on even sampling the power equals |X_k|^2 / N from `dft` for both models; recovery of a sinusoid and an offset from uneven samples; refusals of degenerate input).
6. Fourier route: A non-uniform FFT (or extirpolation onto a regular grid followed by an FFT) would evaluate the sums over samples for a regular frequency grid in roughly N log N + F log F instead of N F; it is an approximation controlled by a tolerance, and real-input FFT or general-length FFT do not apply because the sample times are irregular.
7. Appropriate: conditional. Only for large N and F with a regular frequency grid and an accepted approximation error; for explicit short frequency lists, or where exact `nan` handling of degenerate frequencies matters, the direct sums are the right method. The module documentation states that the FFT is never applied to irregular data.
8. Difficulty: high. A non-uniform transform is a new numerical component and its tolerance must be reconciled with the degeneracy tests and the floating-mean normal equations.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: the sums become approximations with a user-visible tolerance instead of exact sums, the degenerate-frequency `nan` rule would be evaluated on approximate sums, and results would no longer be reproducible bit for bit.

### `uncertis.measurement.signal.spectral.cross_spectrum`
- Path: `src/uncertis/measurement/signal/spectral.py`
- Read: full
1. Formulation: Welch-averaged one-sided cross spectrum E[conj(X) Y], auto spectra and magnitude-squared coherence for two equally long real records: per segment two forward transforms of the windowed segments, averages of |X_k|^2, |Y_k|^2 and conj(X_k) Y_k scaled by 1/(fs sum w^2), interior bins doubled, bins at k fs / L, k = 0..L//2, no padding; coherence |S_xy|^2 / (S_xx S_yy) of the unscaled averages is `nan` for fewer than two segments; phase is arg of the cross term.
2. Time: Two `dft` calls of length L per segment, K segments: K L log L for a power-of-two L, K L^2 otherwise. The default L is the whole record.
3. Memory: O(N) for the records plus O(L) per segment and three accumulators of L//2 + 1 bins; no dense matrix.
4. Stability: Plain float accumulation; coherence and phase are `nan` where a denominator or the cross term is exactly zero; windows that are identically zero are refused; no rescaling for extreme magnitudes is done (unlike `welch_psd`).
5. Evidence: `tests/test_measurement_spectral.py` (property: unit coherence and equality with the Welch density for a signal against itself; closed form: phase -2 pi k d / L for a known delay of an on-bin sinusoid; statistical: mean coherence 1/K for independent noise; `nan` cases).
6. Fourier route: general-length FFT through `dft`; a real-input FFT could process the two real segments with one complex transform (a standard pairing) and halve the transforms; no FFT correlation is involved because the average is over segments in the frequency domain.
7. Appropriate: conditional. Worthwhile for long records with non-power-of-two segment length; for the common short power-of-two segments the radix-2 branch is already used.
8. Difficulty: low. Two transform calls inside the segment loop whose results are consumed bin by bin.
9. Consumers: none found inside `src/uncertis` apart from the re-export (documented in the module); exported from `uncertis.measurement`.
10. Assumption changes: none in the definition; pairing two real segments in one complex transform changes rounding at the 1e-16 level; the method selector is not exposed.

### `uncertis.measurement.signal.spectral.stft`
- Path: `src/uncertis/measurement/signal/spectral.py`
- Read: full
1. Formulation: For every full frame i of length L starting at i hop, the forward transform X_k = sum_j w_j x_(i hop + j) exp(-2 pi i k j / L), no scale factor, one-sided bins k = 0..L//2 kept by slicing the full complex transform; the default window is periodic Hann and the default hop is L//2; trailing samples after the last full frame are not analysed.
2. Time: K frames, each one `dft` of length L: K L log L for a power-of-two L, K L^2 otherwise, with K = floor((N - L)/hop) + 1.
3. Memory: O(K L) complex numbers for the stored one-sided frames; no dense N x N matrix.
4. Stability: No guard for extreme magnitudes; an all-zero window is refused; sums are those of `dft`.
5. Evidence: `tests/test_measurement_spectral.py` (closed form: bins 0 and 5 of rectangular frames of a known 64-sample signal; property: per-frame Parseval energy and the overlap-added total for a Hann window with hop L/4; round trip through `ShortTimeFourier.reconstruct`; refusals). The frame lengths read in these tests are 64, 32 and 16.
6. Fourier route: general-length FFT for non-power-of-two L; a real-input FFT would replace the full complex transform followed by slicing; no FFT convolution is involved.
7. Appropriate: conditional. Real-input FFT is a natural fit because the frames are real and half of the result is discarded; for short power-of-two frames the existing path is adequate.
8. Difficulty: low. A single call whose result is sliced.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: none in the definition; stored frames keep the "no scale factor" convention; rounding changes at the 1e-16 level for non-power-of-two L.

### `uncertis.measurement.signal.spectral.ShortTimeFourier.frame_energy`
- Path: `src/uncertis/measurement/signal/spectral.py`
- Read: full
1. Formulation: (1/L) sum over the full two-sided spectrum of |X_k|^2 of one stored frame, rebuilt from the one-sided bins by doubling the interior bins and counting DC (and, for even L, Nyquist) once; equals the energy of the windowed frame by Parseval.
2. Time: O(L) per frame; no transform.
3. Memory: O(1) beyond the stored frame.
4. Stability: plain summation of squared magnitudes; no guards.
5. Evidence: `tests/test_measurement_spectral.py` (property: equality with the directly summed squared windowed samples for each frame, and the summed total against a Hann overlap constant).
6. Fourier route: none; it consumes a spectrum already computed.
7. Appropriate: yes as it is; the cost is linear.
8. Difficulty: low. Nothing to change.
9. Consumers: none found inside `src/uncertis`; the class is exported from `uncertis.measurement`.
10. Assumption changes: none.

### `uncertis.measurement.signal.spectral.ShortTimeFourier.reconstruct`
- Path: `src/uncertis/measurement/signal/spectral.py`
- Read: full
1. Formulation: Weighted overlap-add inverse of the stored frames: each one-sided frame is extended by Hermitian symmetry to length L, inverse transformed with `idft` (sign +, divided by L), real part multiplied by the window again and summed over frames, then divided by the sum of w^2 of the overlapping frames; positions where that sum does not exceed a small multiple of the largest w^2 are `nan`.
2. Time: K inverse transforms of length L: K L log L for a power-of-two L, K L^2 otherwise; plus O(K L) overlap-add.
3. Memory: O(total length) for the numerator and denominator plus O(L) per frame.
4. Stability: Division is guarded by a threshold on the denominator; only the real part is used and the imaginary part is not checked.
5. Evidence: `tests/test_measurement_spectral.py` (round trip: reconstruction of a random record with L = 16 and hop 4 recovers the samples to 1e-11 except where the window sum vanishes, which is `nan`).
6. Fourier route: general-length FFT through `idft`; a real-output inverse FFT would avoid building the Hermitian extension by hand and halve the work.
7. Appropriate: conditional. Useful with a real-output inverse when frames are long; otherwise unchanged.
8. Difficulty: low. One inverse call per frame.
9. Consumers: none found inside `src/uncertis`; the class is exported from `uncertis.measurement`.
10. Assumption changes: none in the definition; a real-output inverse would drop the imaginary part by construction instead of ignoring it.

### `uncertis.measurement.signal.spectral.multitaper_psd`
- Path: `src/uncertis/measurement/signal/spectral.py`
- Read: full (with `sine_tapers`, read as the source of the tapers)
1. Formulation: S_k = (1/K) sum_j |sum_n w_j(n) x_n exp(-2 pi i k n / N)|^2 / fs for K orthonormal sine tapers w_j(n) = sqrt(2/(N+1)) sin(pi j (n+1)/(N+1)), one-sided with interior bins doubled, equal weights, optional mean removal; each transform has the full record length N, bins at k fs / N.
2. Time: K calls of `dft` of length N: K N log N for a power-of-two N, K N^2 otherwise; building the K x N taper table costs K N sine evaluations.
3. Memory: O(K N) for the taper table; no N x N matrix.
4. Stability: Plain float accumulation; no extreme-magnitude rescaling; tapers are generated in closed form (orthonormality is tested).
5. Evidence: `tests/test_measurement_spectral.py` (property: taper orthonormality; statistical: white-noise level 2 sigma^2 / fs within the standard error over 60 records of length 256; closed form: an on-bin sinusoid peaks at its bin for N = 128).
6. Fourier route: general-length FFT through `dft`; a real-input FFT for each tapered real record; the K tapered transforms are independent and could share a plan for the same length.
7. Appropriate: conditional. Worthwhile for long records of non-power-of-two length, where K direct sums of length N are the cost.
8. Difficulty: low. The transform call is isolated in the taper loop.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: none in the definition; no padding is introduced; the docstring of `MultitaperDensity` states that Slepian tapers are not implemented there, whereas `signal/multitaper.py` provides them (documentation point only).

### `uncertis.measurement.signal.spectral.identify_noise_lag1`
- Path: `src/uncertis/measurement/signal/spectral.py`
- Read: full
1. Formulation: Lag-1 sample autocorrelation r1 = sum (z_i - zbar)(z_(i+1) - zbar) / sum (z_i - zbar)^2 of tau-averaged frequency data, delta = r1/(1 + r1), repeated on first differences until the stopping rule of the handbook algorithm holds; power-law exponent p = -2(delta + d). Time-domain, one lag only.
2. Time: O(n) per pass, at most dmax + 1 passes.
3. Memory: O(n).
4. Stability: Refuses constant series and r1 = -1; plain summation.
5. Evidence: `tests/test_measurement_spectral.py` (statistical: identification of white FM, random-walk FM and white PM noise from simulated series; refusals).
6. Fourier route: none useful. An FFT correlation computes all lags in N log N, but only lag 1 is needed.
7. Appropriate: no. One lag in linear time is already minimal.
8. Difficulty: low. Not applicable.
9. Consumers: `allan_deviation_interval` in `signal/spectral.py`; exported from `uncertis.measurement`.
10. Assumption changes: none.

### `uncertis.measurement.signal.spectral.SecondOrderSensor.frequency_response`
- Path: `src/uncertis/measurement/signal/spectral.py`
- Read: full
1. Formulation: H(j omega) = K wn^2 / (wn^2 - omega^2 + 2 j zeta wn omega) at one frequency in hertz (omega = 2 pi f); time convention exp(+j omega t), complex output phasor per input phasor.
2. Time: O(1) per frequency.
3. Memory: O(1).
4. Stability: Negative or non-finite frequencies are refused; a vanishing denominator at an undamped resonance is not guarded in this method (not analysed further).
5. Evidence: `tests/test_measurement_spectral.py` (closed form at special frequencies; step and steady-state comparison against an independently integrated model), `tests/test_measurement_dynamic_calibration.py` and `tests/test_deconvolution_filter_design.py` (used as a response oracle and as an input of the fit and the design).
6. Fourier route: none; it is a closed-form rational function and does not use a transform.
7. Appropriate: no. A transform would only apply to sampled impulse responses, not to this analytic response.
8. Difficulty: low. Not applicable.
9. Consumers: `SecondOrderSensor.sinusoid_error` in the same file; `calibrate_second_order_frequency` in `dynamics/dynamic_calibration.py`; `second_order_sensor_response` in `dynamics/deconvolution_filter_design.py`. The class is exported from `uncertis.measurement`.
10. Assumption changes: none.


### `uncertis.measurement.signal.multitaper.slepian_concentration`
- Path: `src/uncertis/measurement/signal/multitaper.py`
- Read: full
1. Formulation: In-band energy fraction lambda = 2 W r_0 + 2 sum_(t >= 1) r_t sin(2 pi W t) / (pi t) of a taper v, where r_t = sum_i v_i v_(i+t) is the aperiodic (zero-boundary, unnormalised) autocorrelation at lag t and W is the half bandwidth in cycles per sample; this equals the integral of |V(f)|^2 over |f| <= W.
2. Time: N^2: for each of the N - 1 lags one sum of N - t products. There is no N log N branch.
3. Memory: O(N); one lag value at a time, no dense matrix.
4. Stability: Each lag sum and the energy use `math.fsum` (correctly rounded sums); the lag series is then accumulated with plain float addition; no further guard.
5. Evidence: `tests/test_measurement_spectral_ext.py` (independent oracle: concentration equals a Simpson quadrature of |V(f)|^2 over (-W, W) computed from direct cosine and sine sums; agreement with the dense Jacobi eigenvectors; convergence for a record of length 1000; refusal of empty input).
6. Fourier route: The autocorrelation for all lags could be obtained by an FFT correlation of the zero-padded taper (padded to at least 2N - 1, any-length or power-of-two transform) in N log N, followed by the same O(N) weighted sum.
7. Appropriate: conditional. Useful for long tapers (the cost is paid per taper, K times in `slepian_tapers`); not for short tapers, and not where the current correctly rounded lag sums are wanted.
8. Difficulty: low. A single self-contained correlation, and the independent quadrature test already exists.
9. Consumers: `slepian_tapers` in the same file; exported from `uncertis.measurement`.
10. Assumption changes: The zero padding must keep the correlation aperiodic (no wrap-around); the FFT correlation has a rounding error proportional to the largest lag value instead of correctly rounded per-lag sums, which changes concentrations at the 1e-16 level and is most visible when 1 - lambda is very small.

### `uncertis.measurement.signal.multitaper.slepian_tapers`
- Path: `src/uncertis/measurement/signal/multitaper.py`
- Read: full
1. Formulation: The first K discrete prolate spheroidal (Slepian) sequences, computed as eigenvectors of a symmetric tridiagonal matrix that commutes with the band-limiting matrix (Sturm bisection for eigenvalues, inverse iteration with deflation for eigenvectors), followed by the concentration of each taper by `slepian_concentration`. The only Fourier-type step is that concentration; no transform is applied.
2. Time: Sturm bisection is O(N) per step with a fixed step limit per eigenvalue, inverse iteration is O(N + N K) per pass with a fixed number of passes per taper, and the concentrations cost N^2 per taper, so N^2 per taper overall and K N^2 in total; the concentration term dominates for large N.
3. Memory: O(N K) for the tapers; the matrix is held as two vectors, not as a dense N x N array.
4. Stability: Inverse iteration is checked by a residual bound of 1e-8 times the matrix norm and refused above it; Rayleigh quotients and projections use `math.fsum`; signs are fixed by a parity convention.
5. Evidence: `tests/test_measurement_spectral_ext.py` (property: orthonormality, eigenvalue ordering, parity and sign convention; independent oracle: eigenvectors of the dense band-limiting matrix by Jacobi iteration; closed-form check of the concentration by quadrature; long-record convergence), `tests/test_spectral_adaptive.py` and `tests/test_multitaper_line_jackknife.py` (as input).
6. Fourier route: only through `slepian_concentration` (FFT correlation); the tridiagonal eigenproblem is not a Fourier computation.
7. Appropriate: conditional. Only the concentration step is a candidate; the rest should be left unchanged.
8. Difficulty: low. Localised to one call.
9. Consumers: `slepian_multitaper_psd` in the same file; `adaptive_multitaper_psd` in `signal/spectral_adaptive.py`; `harmonic_f_test` and `jackknife_multitaper_psd` in `signal/multitaper_line_jackknife.py` (through its taper helper). Exported from `uncertis.measurement`.
10. Assumption changes: none for the tapers themselves; the returned concentration values would change at the rounding level if the correlation were done by FFT.

### `uncertis.measurement.signal.multitaper.slepian_multitaper_psd`
- Path: `src/uncertis/measurement/signal/multitaper.py`
- Read: full
1. Formulation: S_k = sum_j w_j |sum_n v_j(n) x_n exp(-2 pi i k n / N)|^2 / fs for K Slepian tapers v_j of unit energy, weights equal or proportional to the concentration eigenvalues and normalised to sum one, one-sided with interior bins doubled, optional mean removal, bins at k fs / N; degrees of freedom 2 (sum w)^2 / sum w^2.
2. Time: K calls of `dft` of length N: K N log N for a power-of-two N, K N^2 otherwise; plus the cost of `slepian_tapers` (K N^2) unless precomputed tapers are passed.
3. Memory: O(K N) for the tapers; no N x N matrix.
4. Stability: Weights and degrees of freedom use `math.fsum`; the squared magnitudes are accumulated in plain float addition; a non-positive weight sum is refused.
5. Evidence: `tests/test_measurement_spectral_ext.py` (statistical: white-noise level 2 sigma^2 / fs for both weight options over 120 records of length 256; integral of the density approximately equals the variance; closed form: an on-bin tone peaks at its bin for N = 128; metadata and refusals), `tests/test_multitaper_line_jackknife.py` and `tests/test_spectral_adaptive.py` (used as a reference density).
6. Fourier route: general-length FFT through `dft`; real-input FFT for each tapered real record.
7. Appropriate: conditional. Worthwhile for long records whose length is not a power of two; precomputed tapers already avoid the dominant taper cost for repeated records.
8. Difficulty: low. The transform call is isolated in the taper loop.
9. Consumers: none found inside `src/uncertis` apart from the re-export (referenced in docstrings of `signal/multitaper_line_jackknife.py` and `signal/spectral_adaptive.py`); exported from `uncertis.measurement`.
10. Assumption changes: none in the definition; no padding is introduced; rounding at the 1e-16 level changes for non-power-of-two N.


### `uncertis.measurement.signal.multitaper_line_jackknife.harmonic_f_test`
- Path: `src/uncertis/measurement/signal/multitaper_line_jackknife.py`
- Read: full (with the private helper `_eigencoefficients`, which contains both transform routes)
1. Formulation: Thomson harmonic F-test from the eigencoefficients y_j(f) = sum_n v_j(n) x_n exp(-2 pi i f n) of K Slepian tapers (sign negative, f in cycles per sample, no scale, one-sided frequencies strictly inside (0, fs/2)); a regression on the taper sums U_j gives the line amplitude mu, the statistic (K - 1)|mu|^2 sum U^2 / SSR and its F(2, 2K - 2) tail probability. With no frequencies given, the interior DFT bins 1..(N-1)//2 are tested through `dft` of each tapered record; with explicit frequencies each y_j(f) is a direct sum over the N samples.
2. Time: Default bin grid: K calls of `dft` of length N, K N log N for a power-of-two N and K N^2 otherwise. Explicit frequencies: K F N, with F the number of frequencies, from a nested taper x frequency x sample loop that does not call `dft`; there is no N log N branch for this route. The Slepian tapers cost K N^2 unless supplied.
3. Memory: O(K N) for the tapers and O(K F) for the eigencoefficients (F = (N-1)//2 on the default grid); no N x N matrix.
4. Stability: In the explicit route the phase factor exp(-2 pi i f k) is advanced by repeated multiplication and re-anchored by a fresh `cmath.exp` every 64 samples to limit error growth; the taper sums, the sum of squares of the taper sums and the residual sum of squares use `math.fsum`; the residual is computed directly (not by subtraction) to keep relative accuracy when a line dominates; a zero residual gives an infinite statistic.
5. Evidence: `tests/test_multitaper_line_jackknife.py` (round trip between routes: the bin-grid route and the explicit-frequency route agree to 1e-12 for the coefficient and 1e-10 in relative F at N = 128; closed form for the p-value and critical value; recovery of a simulated line; property: scale and offset invariance and taper-sum parity; statistical size in white and coloured noise; refusals).
6. Fourier route: The default grid already uses `dft` and would gain from a general-length FFT and real-input FFT. The explicit-frequency route is a DFT evaluated at arbitrary frequencies, so a chirp-z (zoom) transform for an equally spaced list, a non-uniform FFT otherwise, or selection of bins from one full FFT when the frequencies are bins, would change its cost from K F N to about K (N + F) log(N + F).
7. Appropriate: conditional. For a few frequencies the direct sum is cheaper and exact; for dense frequency lists on a regular grid a chirp-z route is appropriate; a non-uniform FFT would add an approximation error that the 1e-12 agreement test between the two routes does not currently allow.
8. Difficulty: medium. A chirp-z transform is self-contained, but the route-agreement test and the sign and scale conventions must be preserved.
9. Consumers: none found inside `src/uncertis` apart from the re-export (mentioned in the docstring of `jackknife_multitaper_psd`); exported from `uncertis.measurement`.
10. Assumption changes: the definition of the coefficients does not change (aperiodic sum, tapered record, no padding); a chirp-z transform pads internally to a length of at least N + F - 1 but its output is the same sum; the rounding pattern at the 1e-16 level changes, and the bin-versus-explicit agreement bound of the test may need rechecking.

### `uncertis.measurement.signal.multitaper_line_jackknife.jackknife_multitaper_psd`
- Path: `src/uncertis/measurement/signal/multitaper_line_jackknife.py`
- Read: full
1. Formulation: At every bin k = 0..N//2 the eigenspectra |y_j(k/N)|^2 of K Slepian tapers (same transform and sign as `slepian_multitaper_psd`, from `dft` of the tapered mean-removed record) are combined with equal or eigenvalue weights, one-sided with interior bins doubled, and a delete-one-taper jackknife of the log estimate gives a bias-corrected value and a Student-t interval exp(l_J +- t sqrt(Var_J)).
2. Time: K calls of `dft` of length N (K N log N for a power-of-two N, K N^2 otherwise) plus about K^2 operations per bin for the jackknife (K^2 N / 2 in total), plus the K N^2 taper cost unless supplied.
3. Memory: O(K N); the eigencoefficients are held for all bins; no N x N matrix.
4. Stability: Weights use `math.fsum`; the jackknife sums use `math.fsum`; a bin whose estimate is exactly zero is refused.
5. Evidence: `tests/test_multitaper_line_jackknife.py` (independent oracle: the density equals `slepian_multitaper_psd` to 1e-12 and the interval half-width equals the t quantile times the jackknife standard deviation, N = 128; hand cases for the jackknife; statistical coverage for AR(1) and AR(2) spectra; refusals).
6. Fourier route: general-length FFT and real-input FFT through `dft`, as for `slepian_multitaper_psd`.
7. Appropriate: conditional. The transform is a minor part of the cost for large K; worthwhile for long non-power-of-two records.
8. Difficulty: low. The transform enters only through `_eigencoefficients`.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: none in the definition; rounding changes at the 1e-16 level for non-power-of-two N, which the 1e-12 density comparison with `slepian_multitaper_psd` tolerates.


### `uncertis.measurement.signal.spectral_adaptive.adaptive_multitaper_psd`
- Path: `src/uncertis/measurement/signal/spectral_adaptive.py`
- Read: full
1. Formulation: Eigenspectra |sum_n v_j(n) x_n exp(-2 pi i k n / N)|^2 of K Slepian tapers (forward sign, no scale, bins k = 0..N//2, no padding) from `dft` of each tapered mean-removed record; each bin is then combined by the Thomson adaptive weights through the fixed-point iteration of `adaptive_combine`, one-sided with interior bins doubled and divided by fs.
2. Time: K calls of `dft` of length N (K N log N for a power-of-two N, K N^2 otherwise), plus the weight iteration, at most `max_iter` passes of O(K) per bin; plus the K N^2 taper cost unless tapers are supplied.
3. Memory: O(K N) for the tapers and for the stored eigenspectra and weights; no N x N matrix.
4. Stability: The variance default and sums use `math.fsum`; the iteration has a relative tolerance and an iteration limit, and reports convergence; transform sums are those of `dft`.
5. Evidence: `tests/test_spectral_adaptive.py` (independent oracle: eigenspectra from an explicit direct sum with `cmath.exp` at N = 32 reproduce the estimate; equality of the eigenspectra with those of the existing multitaper code; fixed-point and degrees-of-freedom checks per bin; statistical white-noise level and simulations for AR(1) and AR(2) records at N = 128).
6. Fourier route: general-length FFT and real-input FFT through `dft`, as for the other multitaper estimators.
7. Appropriate: conditional. The transform is the dominant cost for long non-power-of-two records; for short records the existing path is adequate.
8. Difficulty: low. The transform call is isolated in the taper loop.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: none in the definition; rounding at the 1e-16 level changes for non-power-of-two N, which enters the iteration only through a tolerance of 1e-12 relative.

### `uncertis.measurement.signal.spectral_adaptive.ar_autocovariance`
- Path: `src/uncertis/measurement/signal/spectral_adaptive.py`
- Read: full
1. Formulation: Autocovariances gamma(0..K) of a stationary autoregressive process from the Yule-Walker equations, solved as a dense (p + 1) x (p + 1) linear system for gamma(0..p) and continued by the recursion gamma(k) = sum_j phi_j gamma(k - j); a correlation sequence in the time domain, no transform.
2. Time: p^3 for the linear solve and K p for the recursion.
3. Memory: O(p^2) for the small system; no N x N matrix.
4. Stability: Stationarity is not checked (stated in the docstring: an invalid polynomial gives a singular or meaningless system); the recursion uses `math.fsum`.
5. Evidence: `tests/test_spectral_adaptive.py` (independent oracle: agreement with a state-space autocovariance routine to 1e-10 relative for three AR models; closed form for AR(1) at lag 0).
6. Fourier route: none appropriate; an inverse FFT of the AR spectrum would give an aperiodic-wrapped approximation of the autocovariance, not the exact Yule-Walker values.
7. Appropriate: no. The orders are small and exactness matters.
8. Difficulty: low. Not applicable.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: none.

### `uncertis.measurement.signal.spectral_adaptive.ar_spectrum`
- Path: `src/uncertis/measurement/signal/spectral_adaptive.py`
- Read: full
1. Formulation: Two-sided spectrum s2 / |1 - sum_j phi_j exp(-2 pi i f j)|^2 at one frequency f in cycles per sample (sign negative, an evaluation of the polynomial on the unit circle).
2. Time: O(p) per frequency; a grid of F frequencies costs F p when the caller loops.
3. Memory: O(p).
4. Stability: Direct complex sum with `cmath.exp`; a zero of the polynomial on the unit circle is not guarded.
5. Evidence: `tests/test_spectral_adaptive.py` (closed form: the midpoint-rule integral of the spectrum over [-1/2, 1/2] with 20000 points equals gamma(0) for three AR models); `tests/test_multitaper_line_jackknife.py` (used as the true spectrum in coverage and power tests).
6. Fourier route: For a regular frequency grid of F points an FFT of the zero-padded coefficient vector evaluates the polynomial at all grid points in F log F; for a single frequency or a small p no transform helps.
7. Appropriate: no for the function as written (one frequency per call); conditional for callers that evaluate dense grids.
8. Difficulty: low. A padded real-input transform of the coefficients.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: the grid would have to be the DFT grid of the chosen padded length (k / F cycles per sample), not arbitrary frequencies; rounding changes at the 1e-16 level.

### `uncertis.measurement.signal.spectral_adaptive.eigenspectrum_expectation`
- Path: `src/uncertis/measurement/signal/spectral_adaptive.py`
- Read: full
1. Formulation: E|sum_n v_n x_n exp(-2 pi i f n)|^2 = a(0) gamma(0) + 2 sum_(h >= 1) a(h) gamma(h) cos(2 pi f h) for a taper v and an autocovariance sequence gamma, where a(h) = sum_n v_n v_(n+h) is the aperiodic autocorrelation of the taper; evaluated at one frequency in cycles per sample.
2. Time: N^2 per frequency: for every lag h a sum of N - h products, then one cosine per lag; there is no N log N branch.
3. Memory: O(N); no dense matrix.
4. Stability: Each lag sum of the taper autocorrelation and the zero-lag energy use `math.fsum`; the lag series is accumulated in plain float addition.
5. Evidence: `tests/test_spectral_adaptive.py` (independent oracle: equality with the explicit double sum over taper pairs, N = 16, to 1e-12 relative; use inside the leakage-bias test).
6. Fourier route: The taper autocorrelation a(h) for all lags is an FFT correlation of the zero-padded taper (N log N, computed once per taper); the remaining cosine sum over h at several frequencies is a real transform of a(h) gamma(h) that an FFT evaluates on a regular grid.
7. Appropriate: conditional. Useful for long tapers or many frequencies; for the short tapers used in the tests the direct sum is adequate and exact.
8. Difficulty: low. The autocorrelation step is separable and has an oracle in the existing double-sum test.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: padding must keep the taper correlation aperiodic; the correctly rounded per-lag sums would become an FFT rounding error proportional to the largest lag value (1e-16 level).


### `uncertis.measurement.signal.noise_models.WhiteNoise.psd`
- Path: `src/uncertis/measurement/signal/noise_models.py`
- Read: full (method body)
1. Formulation: One-sided power spectral density of sampled white noise, 2 sigma^2 dt, independent of frequency; hertz, quantity squared per hertz.
2. Time: O(1).
3. Memory: O(1).
4. Stability: Not analysed in the code beyond the positivity check of dt.
5. Evidence: `tests/test_measurement_noise_models.py` (closed form: the level at one frequency; statistical agreement of the Welch density of simulated noise within a 4 percent band).
6. Fourier route: none; it is a closed-form value and does not use a transform.
7. Appropriate: no. No sum or transform is involved.
8. Difficulty: low. Not applicable.
9. Consumers: none found inside `src/uncertis` other than through the `NoiseModel` protocol; the class is exported from `uncertis.measurement`.
10. Assumption changes: none.

### `uncertis.measurement.signal.noise_models.GaussMarkov.psd`
- Path: `src/uncertis/measurement/signal/noise_models.py`
- Read: full (method body, with `continuous_psd`)
1. Formulation: One-sided PSD of the sampled first-order Gauss-Markov process, 2 dt sigma^2 (1 - phi^2) / (1 - 2 phi cos(2 pi f dt) + phi^2), evaluated through the equivalent form (1 - phi)^2 + 4 phi sin^2(pi f dt) with `expm1` for the small-step cases; the companion `continuous_psd` is the Lorentzian 4 sigma^2 tau / (1 + (2 pi f tau)^2).
2. Time: O(1) per frequency.
3. Memory: O(1).
4. Stability: The denominator is written as a sum of non-negative terms and the factors 1 - phi and 1 - phi^2 use `math.expm1`, which avoids cancellation for small dt / tau.
5. Evidence: `tests/test_measurement_noise_models.py` (closed form: the sampled density integrates to sigma^2 over [0, fs/2]; limit: agreement with the continuous density for small dt; statistical agreement with the Welch density of simulated records).
6. Fourier route: none; closed-form evaluation. A transform of the autocovariance would give the same function only after truncation of the lag series.
7. Appropriate: no. The closed form is exact and O(1).
8. Difficulty: low. Not applicable.
9. Consumers: `FlickerApproximation.psd` in the same file; exported from `uncertis.measurement` (class `GaussMarkov`).
10. Assumption changes: none.

### `uncertis.measurement.signal.noise_models.RandomWalk.psd`
- Path: `src/uncertis/measurement/signal/noise_models.py`
- Read: full (method body, with `continuous_psd`)
1. Formulation: One-sided PSD of the sampled random walk, 2 dt (q dt) / (2 - 2 cos(2 pi f dt)), infinite at f = 0 (refused); the continuous companion is q / (2 pi^2 f^2).
2. Time: O(1).
3. Memory: O(1).
4. Stability: Refuses a vanishing denominator; the denominator 2 - 2 cos(w) loses relative accuracy for very small w (not analysed in the code).
5. Evidence: `tests/test_measurement_noise_models.py` (limit: agreement with the continuous density for small dt; closed-form slope of -2 in log-log; statistical agreement with the Welch density; refusal at f = 0).
6. Fourier route: none; closed form.
7. Appropriate: no. Exact and O(1).
8. Difficulty: low. Not applicable.
9. Consumers: none found inside `src/uncertis`; exported from `uncertis.measurement` (class `RandomWalk`).
10. Assumption changes: none.

### `uncertis.measurement.signal.noise_models.FlickerApproximation.psd`
- Path: `src/uncertis/measurement/signal/noise_models.py`
- Read: full (method body, with `continuous_psd`)
1. Formulation: One-sided PSD of the sampled sum of first-order Gauss-Markov terms with log-spaced corner frequencies that approximates 1/f noise; the sum of the `GaussMarkov.psd` values of the terms, accumulated with `math.fsum`.
2. Time: O(M) per frequency for M terms.
3. Memory: O(M) for the tuple of terms, which the `terms` property builds on each access.
4. Stability: `math.fsum` over the terms; the accuracy of the approximation to 1/f in the band is reported by a separate method (`max_relative_error`), not analysed here.
5. Evidence: `tests/test_measurement_noise_models.py` (closed form: level scaling and a slope of -1 in log-log; statistical agreement with the Welch density of simulated records).
6. Fourier route: none; closed form per term.
7. Appropriate: no. O(M) per frequency with small M.
8. Difficulty: low. Not applicable.
9. Consumers: none found inside `src/uncertis`; exported from `uncertis.measurement` (class `FlickerApproximation`).
10. Assumption changes: none.

## Dynamic measurement (`measurement/dynamics`)


### `uncertis.measurement.dynamics.deconvolution_regularized.circulant_matrix`
- Path: `src/uncertis/measurement/dynamics/deconvolution_regularized.py`
- Read: full
1. Formulation: The dense N x N matrix C[i][j] = h[(i - j) mod N] of the circular (periodic) convolution with the impulse response h zero-padded to length N; C x is the circular convolution of x with h.
2. Time: N^2 to build; a product C x costs N^2 when the matrix is used.
3. Memory: N^2 (a tuple of N tuples of N floats).
4. Stability: Pure copying of values; no arithmetic.
5. Evidence: `tests/test_measurement_deconvolution_regularized.py` (independent oracle: the matrix-vector product equals the circular convolution written from its definition for N = 5 to 1e-14; used as the dense reference for `wiener_deconvolution` at N = 8 and 12).
6. Fourier route: The matrix is diagonalised by the DFT, so the product C x is an FFT circular convolution in N log N without forming the matrix; the matrix itself is only needed where a dense reference or dense algebra is wanted.
7. Appropriate: no for the matrix constructor, which is a dense reference object (it is used in tests and in the documentation of the Wiener estimator, and has no consumer inside `src/uncertis`); the FFT route concerns the callers that apply it.
8. Difficulty: low. Not applicable to the constructor.
9. Consumers: none found inside `src/uncertis` apart from the re-export and the docstring of `wiener_deconvolution`; exported from `uncertis.measurement`.
10. Assumption changes: none for the constructor; an FFT product would keep the periodic boundary and agree to rounding.

### `uncertis.measurement.dynamics.deconvolution_regularized.regularized_deconvolution`
- Path: `src/uncertis/measurement/dynamics/deconvolution_regularized.py`
- Read: full
1. Formulation: Tikhonov deconvolution of a sampled record through the causal (lower-triangular, zero-boundary) convolution matrix H[i][j] = h[i - j] of a known impulse response, with regularisation parameter chosen by the discrepancy principle or generalised cross-validation; reports the estimate, its covariance, the resolution matrix and, for a supplied true signal, the bias (R - I) x and the mean squared error. The convolution is a dense matrix, not a transform.
2. Time: N^3 for the normal equations and their inverse in `tikhonov_deconvolution`, plus a grid of parameter values for the parameter choice; the convolution matrix is built in N^2.
3. Memory: N^2 and several dense N x N matrices (operator, normal matrix, gain, resolution, covariance); the default `max_samples` of 400 limits N in the Tikhonov routine.
4. Stability: Normal equations are formed explicitly; the underlying routine reports a gap check flag "normal_equations_inaccurate"; behaviour for ill-conditioned operators is that of the Tikhonov routine (not read in this function).
5. Evidence: `tests/test_measurement_deconvolution_regularized.py` (closed form: an exact rational solution at N = 3; Monte Carlo mean, covariance and mean squared error; GCV and discrepancy choices against independently computed criteria).
6. Fourier route: The product H x of a Toeplitz operator is a linear convolution that FFT with zero padding to at least N + p - 1 can apply in N log N, which would help only iterative solvers; the dense solve, the resolution matrix and the covariance require the dense operator.
7. Appropriate: no. The result consists of dense matrices (covariance, resolution) and exactness matters more than speed.
8. Difficulty: high. It would require an iterative solver and loss of the dense outputs.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: The boundary is zero (causal), unlike the periodic boundary of `wiener_deconvolution`; an FFT application would need zero padding to keep that boundary, and the estimate would no longer be the exact dense solution.

### `uncertis.measurement.dynamics.deconvolution_regularized.wiener_deconvolution`
- Path: `src/uncertis/measurement/dynamics/deconvolution_regularized.py`
- Read: full (with `_spectrum`)
1. Formulation: Frequency-domain Wiener filter of the circular convolution y = C x + e: with H = dft(h zero-padded to N) and Y = dft(y) (forward sign negative, no scale), W_k = conj(H_k) S_x(k) / (|H_k|^2 S_x(k) + S_n(k)), estimate x = idft(W Y); it also returns the response W H, the sampling spectrum |W|^2 S_n and the error spectrum S_x S_n / (|H|^2 S_x + S_n). The prior spectra must be symmetric S_k = S_(N-k) to 1e-9 relative, and the estimate must be real to 1e-9 relative.
2. Time: Three transforms of the record length N (the padded impulse response, the data, and the inverse): N log N for a power-of-two N, N^2 for any other N through the direct sum; the per-bin arithmetic is N. The module documentation states the N^2 case.
3. Memory: O(N) vectors; no dense matrix.
4. Stability: Guards are the symmetry check of the spectra, positivity of the noise spectrum and the imaginary-part tolerance; division is by |H|^2 S_x + S_n, which is positive because S_n > 0; transform sums are those of `dft`.
5. Evidence: `tests/test_measurement_deconvolution_regularized.py` (independent oracle: with white priors the estimate equals the dense Tikhonov solution with the circulant matrix at N = 8 and N = 12; coloured spectra equal a dense Bayesian posterior at N = 10, including the filter, the bias and the variances; simulation check of the posterior error; refusals).
6. Fourier route: general-length FFT for the non-power-of-two lengths (N = 12 and N = 10 occur in tests); real-input FFT for the data and the real impulse response, with a real-output inverse; the filter is already applied bin by bin.
7. Appropriate: conditional. Yes for long records with non-power-of-two length; the tested lengths are small.
8. Difficulty: low. Three transform calls with a fixed convention, and dense oracles already exist.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: none in the definition (periodic boundary, impulse response zero-padded to the record length, no padding to a longer length); the imaginary-part check would be unchanged with a real-output inverse, which makes it trivially satisfied.

### `uncertis.measurement.dynamics.deconvolution_regularized.WienerDeconvolution.bias_at`
- Path: `src/uncertis/measurement/dynamics/deconvolution_regularized.py`
- Read: full
1. Formulation: Bias (W H - 1) X of the Wiener estimate for a hypothetical true signal: forward transform of the reference, multiplication of each bin by (response_k - 1), inverse transform, real part.
2. Time: Two transforms of length N: N log N for a power-of-two N, N^2 otherwise; plus N for the bin products.
3. Memory: O(N).
4. Stability: Inherits `dft` and `idft`; the real part is taken without a check of the imaginary part.
5. Evidence: `tests/test_measurement_deconvolution_regularized.py` (independent oracle: the bias equals the dense route in the coloured-spectra test at N = 10).
6. Fourier route: general-length FFT and real-input FFT through `dft` and `idft`.
7. Appropriate: conditional. As for `wiener_deconvolution`.
8. Difficulty: low. Two transform calls.
9. Consumers: none found inside `src/uncertis`; the class is exported from `uncertis.measurement`.
10. Assumption changes: none beyond rounding at the 1e-16 level.

### `uncertis.measurement.dynamics.deconvolution_regularized.uncertain_operator_deconvolution`
- Path: `src/uncertis/measurement/dynamics/deconvolution_regularized.py`
- Read: full (with the dense matrix operations visible in its body; `_symmetric_matrix` not read in full)
1. Formulation: Propagates the covariance U of the impulse-response coefficients into a Tikhonov deconvolution through the derivative of x_hat = (H' W H + lambda^2 L'L)^-1 H' W y with respect to each coefficient h_k, with H the causal convolution matrix; the shift matrices T_k = dH/dh_k are applied as index shifts, not as matrices. Cov x_hat = G S G' + J U J'.
2. Time: N^3 for the dense products and the inverse of the normal matrix, plus p N^2 for the p columns of the Jacobian.
3. Memory: N^2 for the operator, weight, normal matrix and its inverse, plus N p for the Jacobian.
4. Stability: Inherits the Tikhonov routine for the nominal estimate; the dense inverse is by `inverse_spd`; the parameter is held fixed when it was chosen from the data, which is flagged.
5. Evidence: `tests/test_measurement_deconvolution_regularized.py` (independent oracle: Jacobian against central differences; Monte Carlo covariance and cross covariance; agreement of the convolution matrix with an independent Toeplitz construction; block structure and refusals).
6. Fourier route: none for the dense algebra; the shifted products could be applied by FFT convolution but the covariance outputs are dense.
7. Appropriate: no. The outputs are dense N x N covariances and the cost is dominated by dense linear algebra.
8. Difficulty: high. Not a transform problem.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: zero (causal) boundary as in `regularized_deconvolution`; any FFT application of the operator would need zero padding.


### `uncertis.measurement.dynamics.dynamic_calibration.convolution_matrix`
- Path: `src/uncertis/measurement/dynamics/dynamic_calibration.py`
- Read: full
1. Formulation: The lower-triangular Toeplitz matrix H[i][j] = h[i - j] for 0 <= i - j < len(h) and zero otherwise, so that H x is the causal (zero-boundary, aperiodic) convolution of x with h, with `rows` outputs (default N) and `size` inputs.
2. Time: rows x size operations to build; a product H x costs rows x size.
3. Memory: rows x size, a dense tuple of tuples; no size check inside the function (the callers apply `max_samples`).
4. Stability: Pure copying of values; no arithmetic.
5. Evidence: `tests/test_measurement_dynamic_calibration.py` and `tests/test_measurement_deconvolution_regularized.py` (independent oracle: agreement with an independently built Toeplitz matrix and with the impulse-response matrix of an IIR filter; the dense matrix-product test of the FIR covariance).
6. Fourier route: Applying the operator to a vector is a linear convolution that an FFT (zero padding to at least N + len(h) - 1, general-length or power-of-two) computes in N log N; the matrix itself is needed wherever dense algebra is performed on it.
7. Appropriate: no for the matrix constructor, because every consumer uses the matrix as a dense object (normal equations, covariance sandwiches); an FFT route would concern a new operator-application function rather than this one.
8. Difficulty: low for a separate FFT convolution; not applicable to this function.
9. Consumers: `filter_matrix` and `fir_filter_covariance` in the same file; `regularized_deconvolution` and `uncertain_operator_deconvolution` in `dynamics/deconvolution_regularized.py`; `_operator_matrix` in `dynamics/tv_reconstruction.py`. Exported from `uncertis.measurement`.
10. Assumption changes: A FFT application must pad to keep the zero boundary and the aperiodic convolution; a periodic (circular) FFT product without padding would change the first len(h) - 1 outputs.

### `uncertis.measurement.dynamics.dynamic_calibration.filter_matrix`
- Path: `src/uncertis/measurement/dynamics/dynamic_calibration.py`
- Read: full (with the private builder `_iir_matrix`)
1. Formulation: The causal N x N matrix H with y = H x for zero initial state; an FIR filter (denominator (1,)) gives `convolution_matrix` of the taps, a monic first- or second-order denominator is evaluated by the transposed direct form II state recursion in which each state component is carried as its row of dependence on the whole input, without using the impulse response.
2. Time: FIR: N^2. IIR with state dimension n (one or two): about n N^2, because each of the N steps updates n state rows of length N.
3. Memory: N^2 for the matrix, plus n rows of length N for the state.
4. Stability: Time-domain recursion with no transform; the filter is not stabilised (poles are reported by the covariance routine, not here); behaviour for unstable filters is not guarded.
5. Evidence: `tests/test_measurement_dynamic_calibration.py` (independent oracle: the IIR matrix equals the matrix built from the filter's impulse response; first-order ZOH step and noise), `tests/test_measurement_iir_cascade_timing.py`, `tests/test_engineering_acceptance_fixtures.py` (use).
6. Fourier route: none for the matrix. Applying the filter to a signal could use an FFT convolution of the impulse response (FIR exactly, IIR truncated), but the function exists to return the dense matrix.
7. Appropriate: no. The dense matrix is the product.
8. Difficulty: not applicable.
9. Consumers: none found inside `src/uncertis` apart from the re-export and the docstring of `tikhonov_deconvolution`; exported from `uncertis.measurement`.
10. Assumption changes: none.

### `uncertis.measurement.dynamics.dynamic_calibration.fir_filter_covariance`
- Path: `src/uncertis/measurement/dynamics/dynamic_calibration.py`
- Read: full
1. Formulation: Output y_n = sum_k b_k x_(n-k) with zero signal before the start (aperiodic convolution) and its covariance B S_x B' + J S_b J', with B the Toeplitz matrix of the taps, S_x the dense signal covariance and J[n][k] = x_(n-k) the Jacobian with respect to the taps; modes "same" (all N outputs) and "valid" (from index L - 1).
2. Time: N^3 for the sandwich of the dense N x N matrices (the Toeplitz structure is not exploited), plus N L for the Jacobian and N^2 for the matrix-vector output.
3. Memory: N^2 for the Toeplitz matrix, the input covariance and the output covariance; `max_samples` (default 2000) refuses larger records.
4. Stability: The signal covariance is validated by a helper (not read); no summation method or cancellation guard is visible in the function body.
5. Evidence: `tests/test_measurement_dynamic_calibration.py` (independent oracle: output covariance equals a dense matrix product; coefficient term and valid mode; joint Monte Carlo; a published-example filter covariance of a mean), `tests/test_engineering_acceptance_fixtures.py` (use).
6. Fourier route: The output vector is an FFT linear convolution in N log N; the covariance of a stationary input has Toeplitz structure for which FFT-based products apply, but the function accepts an arbitrary dense covariance, so the dense sandwich cannot be replaced in general.
7. Appropriate: no. The covariance is a dense N x N result of arbitrary correlation, and exactness matters; the size is capped at 2000.
8. Difficulty: high. A structured path would require a new input type (a stationary covariance) rather than a change of algorithm.
9. Consumers: `input_error_budget` in `dynamics/deconvolution_filter_design.py`; exported from `uncertis.measurement`.
10. Assumption changes: aperiodic boundary with zero start-up must be preserved (zero padding); circular FFT products would wrap the start-up transient.

### `uncertis.measurement.dynamics.dynamic_calibration.iir_filter_covariance`
- Path: `src/uncertis/measurement/dynamics/dynamic_calibration.py`
- Read: full (with `_iir_run` known only through its call)
1. Formulation: Output of a first- or second-order IIR filter in transposed direct form II and its exact covariance H S_x H' plus the coefficient term J S_theta J' (forward-mode derivative of the recursion) and an initial-state term Phi P_0 Phi'; all in the time domain, with poles and a stability flag reported and no transform.
2. Time: n N^2 for the dense matrix H (see `filter_matrix`), N^3 for each dense sandwich, and O(N n (M + n)) for the recursion with its tangent recursion; with n at most two.
3. Memory: N^2 for H and each covariance; `max_samples` (default 2000) refuses larger records.
4. Stability: The filter is not stabilised; an unstable filter is flagged, not altered; recursion-based, so cancellation in the dense matrix is not analysed in the code.
5. Evidence: `tests/test_measurement_dynamic_calibration.py` (independent oracle: the matrix equals the impulse-response matrix; Jacobian and covariance of the coefficients; initial-state covariance; joint Monte Carlo; flagged unstable filter), `tests/test_measurement_iir_cascade_timing.py` and `tests/test_measurement_armax.py` (use).
6. Fourier route: none appropriate; an IIR filter is not a finite convolution, and the covariance is dense.
7. Appropriate: no. The structure is a state recursion with dense outputs.
8. Difficulty: not applicable.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: none.

### `uncertis.measurement.dynamics.dynamic_calibration.tikhonov_deconvolution`
- Path: `src/uncertis/measurement/dynamics/dynamic_calibration.py`
- Read: full (with `Deconvolution.bias_at` and `_penalty_gram`; the stacked-QR solver and the parameter-choice routines it calls were not read)
1. Formulation: Tikhonov-regularised estimate of the input of a known linear sensor y = H x + e from a dense operator H (any matrix; `convolution_matrix` and `filter_matrix` are the intended inputs), by whitening with the Cholesky factor of the noise covariance, choosing lambda by the discrepancy principle or generalised cross-validation, and forming the gain, resolution and covariance matrices from the regularised normal equations. The convolution is contained in the operator and is not computed here. `Deconvolution.bias_at` is the dense product (R - I) x.
2. Time: N^3 for the normal matrix, its inverse and the products; N^2 m for the penalty Gram entries when a difference penalty is used; plus the parameter search over `points` values.
3. Memory: N^2 for the operator, the normal matrix, the gain and the resolution; `max_samples` (default 400) refuses larger N.
4. Stability: The estimate itself comes from a stacked QR solve of the whitened problem, and the dense normal-equation gain is compared with it: a relative gap above 1e-6 raises the flag "normal_equations_inaccurate".
5. Evidence: `tests/test_measurement_dynamic_calibration.py` (property: noise-free recovery and the bias identity; independent oracle: Monte Carlo covariance and bias for fixed lambda; discrepancy target attained; GCV and difference penalty; full-covariance whitening; unregularised inverse equals the difference equation for a first-order sensor), `tests/test_measurement_deconvolution_regularized.py` and `tests/test_measurement_tv_order_selection.py` (use).
6. Fourier route: none for the dense solve. For a circulant operator the same estimate is obtained bin by bin by the transform route that `wiener_deconvolution` implements, which changes the boundary assumption.
7. Appropriate: no. The dense outputs (covariance, resolution) are the purpose, and the sizes are capped.
8. Difficulty: high. A transform route is a different estimator (periodic boundary) rather than a faster evaluation.
9. Consumers: `regularized_deconvolution` and `uncertain_operator_deconvolution` in `dynamics/deconvolution_regularized.py`; exported from `uncertis.measurement`.
10. Assumption changes: Replacing the dense operator by a circulant one changes the boundary from zero start-up to periodic and the estimate with it.

### `uncertis.measurement.dynamics.dynamic_calibration.calibrate_second_order_frequency`
- Path: `src/uncertis/measurement/dynamics/dynamic_calibration.py`
- Read: full
1. Formulation: Levenberg-Marquardt fit of (omega_n, zeta, K) of a second-order sensor to measured amplitude ratios and phases at M frequencies, with residuals (g_i - |H(j omega_i)|) / sigma_g and wrapped (phi_i - arg H(j omega_i)) / sigma_phi, where H is the closed-form `SecondOrderSensor.frequency_response`; no transform of data is involved.
2. Time: M closed-form responses per residual evaluation, times the number of iterations and the finite-difference or Jacobian evaluations of the fit routine (not read here).
3. Memory: O(M).
4. Stability: The phase residual is wrapped to (-pi, pi]; parameters are log-transformed for omega_n and zeta; other behaviour is that of the least-squares routine, not read here.
5. Evidence: `tests/test_measurement_dynamic_calibration.py` (property: recovery of noise-free parameters and agreement with an independent Jacobian; seeded noise and phase wrap; validation).
6. Fourier route: none; the frequency response is evaluated analytically.
7. Appropriate: no. Not a transform computation.
8. Difficulty: not applicable.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: none.


### `uncertis.measurement.dynamics.tv_reconstruction.tv_reconstruction`
- Path: `src/uncertis/measurement/dynamics/tv_reconstruction.py`
- Read: partial — the body of `tv_reconstruction` and the operator helpers `_operator_matrix`, `_hty`, `_apply` were read; the certificate, polishing and result helpers were not.
1. Formulation: Total-variation regularised least squares (1/2)||y - H x||^2 + weight ||D x||_1 by an alternating-direction iteration, where H is the dense causal convolution matrix of a given impulse response (from `convolution_matrix`), a user matrix, or the identity; H x and H' y are dense matrix-vector products. The convolution is not computed by a transform.
2. Time: Forming H'H costs N^2 m, one Cholesky factorisation N^3, and each iteration a pair of triangular solves N^2; up to `max_iter` iterations (default 20000).
3. Memory: N^2 for H, for H'H and for the factor.
4. Stability: Not analysed beyond the refusals: a matrix that is not positive definite, an operator that annihilates constants, and non-convergence raise `ValueError`; products use `math.fsum`.
5. Evidence: `tests/test_measurement_tv_order_selection.py` (independent oracle: exact enumeration of sign patterns for denoising and deconvolution; certificate formula by hand; closed form for a noiseless piecewise-constant signal; zero-weight limit equals least squares).
6. Fourier route: The products H x and H' y with a convolution matrix are linear convolution and correlation; FFT with zero padding would apply them in N log N, but the Gram matrix and the Cholesky factor of the current method are dense.
7. Appropriate: no. The method relies on a dense factorisation, and the product is not the bottleneck.
8. Difficulty: high. It would require an iterative inner solver in place of the Cholesky factor.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: A zero boundary (aperiodic, causal) is used; any FFT application must pad to keep it.


### `uncertis.measurement.dynamics.deconvolution_filter_design.frequency_grid`
- Path: `src/uncertis/measurement/dynamics/deconvolution_filter_design.py`
- Read: full
1. Formulation: The G midpoints w_i = pi (i + 1/2) / G of (0, pi), in radians per sample, used as the frequency grid of the design sums; the points are equally spaced and offset by half a step from zero, so they form a half-sample-shifted grid (frequencies 2 pi (i + 1/2) / (2 G)).
2. Time: O(G).
3. Memory: O(G).
4. Stability: Not analysed in the code; closed-form points.
5. Evidence: `tests/test_deconvolution_filter_design.py` (used as the grid of every design test; no separate property test of the grid was identified).
6. Fourier route: none for the function. The grid is the shifted DFT-type grid of length 2 G, which is what makes FFT or discrete-cosine-transform evaluation of the sums of `design_deconvolution_filter` possible when this grid is used.
7. Appropriate: yes as it is; it only generates points.
8. Difficulty: low. Not applicable.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: none.

### `uncertis.measurement.dynamics.deconvolution_filter_design.butterworth_lowpass`
- Path: `src/uncertis/measurement/dynamics/deconvolution_filter_design.py`
- Read: full
1. Formulation: The Butterworth magnitude 1 / sqrt(1 + (w / w_c)^(2 p)) at each grid frequency (a real, zero-phase magnitude response); closed form.
2. Time: O(G).
3. Memory: O(G).
4. Stability: Power of a ratio; overflow behaviour for huge exponents is not analysed in the code.
5. Evidence: `tests/test_deconvolution_filter_design.py` (used as the low-pass weighting of designs).
6. Fourier route: none; closed form per frequency.
7. Appropriate: no. No sum or transform.
8. Difficulty: low. Not applicable.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: none.

### `uncertis.measurement.dynamics.deconvolution_filter_design.rational_sensor_response`
- Path: `src/uncertis/measurement/dynamics/deconvolution_filter_design.py`
- Read: full
1. Formulation: The frequency response B(z)/A(z) on z = exp(j w) of a rational sensor, B = sum_m b_m z^-m, A = 1 + sum_(m >= 1) a_m z^-m (sign of the exponent negative), evaluated at each grid frequency as direct sums of exponentials, together with the logarithmic derivatives with respect to every coefficient (exp(-j w m) / B and -exp(-j w m) / A).
2. Time: O(G (p + q)) for G frequencies, numerator order p and denominator order q, with one `cmath.exp` per term and frequency and a second pass for the derivative rows.
3. Memory: O(G (p + q)) for the derivative rows; no dense N x N matrix.
4. Stability: Refuses a denominator or numerator whose magnitude at a grid point is at most 1e-9 of its coefficient scale (sum of absolute values); sums use the built-in `sum`.
5. Evidence: `tests/test_deconvolution_filter_design.py` (property and independent oracle: log-derivatives equal central differences; module response equals the sampled response; refusal of a zero on a grid point).
6. Fourier route: For a regularly spaced grid, an FFT of the zero-padded coefficient vectors evaluates B and A on the DFT grid in G log G instead of G (p + q); a zoom (chirp-z) transform would serve the shifted grid of `frequency_grid`. For small p and q the direct sums are cheaper.
7. Appropriate: no for the typical small orders; conditional if orders or grids become large.
8. Difficulty: low. A padded transform of the coefficients, but the grid must be a DFT grid.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: The grid would have to be the transform grid (or a shifted version); arbitrary user grids are accepted today; rounding at the 1e-16 level changes the values that the refusal threshold compares.

### `uncertis.measurement.dynamics.deconvolution_filter_design.second_order_sensor_response`
- Path: `src/uncertis/measurement/dynamics/deconvolution_filter_design.py`
- Read: full
1. Formulation: The continuous second-order response H(j W) = K wn^2 / (wn^2 - W^2 + 2 j zeta wn W) read at W = w fs (angular frequency in rad/s for w in rad/sample), through `SecondOrderSensor.frequency_response`, with analytic logarithmic derivatives in (wn, zeta, K); the effect of sampling the output is not modelled.
2. Time: O(G).
3. Memory: O(G).
4. Stability: Refuses a non-positive sampling rate and a zero gain; a vanishing pole term at an undamped resonance is not guarded.
5. Evidence: `tests/test_deconvolution_filter_design.py` (independent oracle: log-derivatives equal central differences of the logarithm of the response; second-order chain tests).
6. Fourier route: none; closed form.
7. Appropriate: no. Analytic evaluation.
8. Difficulty: low. Not applicable.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: none.

### `uncertis.measurement.dynamics.deconvolution_filter_design.design_deconvolution_filter`
- Path: `src/uncertis/measurement/dynamics/deconvolution_filter_design.py`
- Read: full (with the private factorisation and target helpers known from their calls)
1. Formulation: Least-squares FIR approximation, over real taps g_0..g_N, of the delayed inverse D = L exp(-j w d) / H on a frequency grid: minimises sum_i q_i |G(w_i) - D_i|^2, G(w) = sum_k g_k exp(-j w k); the normal equations have the Toeplitz matrix M_kl = sum_i q_i cos(w_i (k - l)) and right-hand side r_k = sum_i q_i Re(exp(j w_i k) D_i). These are direct sums over the grid, and the achieved response is evaluated at the grid by a further direct sum.
2. Time: O(T G) for the T = N + 1 cosine sums, O(T G) for the right-hand side, O(T^3) for the Cholesky factorisation of the T x T matrix, and O(T G) for the achieved response; no N log N branch.
3. Memory: O(T^2 + G); the normal matrix is a dense T x T Toeplitz matrix built from T distinct values.
4. Stability: Sums over the grid use `math.fsum`; the achieved response uses the built-in `sum`; the factorisation refuses a pivot below 1e-12 times the diagonal; targets are refused where the sensor response vanishes within 1e-9 of its peak.
5. Evidence: `tests/test_deconvolution_filter_design.py` (independent oracle: taps equal an exact rational solution of the normal equations; the normal-equation minimum equals the directly computed residual; the achieved response equals the transform of the taps; a residual-minimum property by quadratic growth; the exact inverse of an all-pole sensor is its denominator; refusals).
6. Fourier route: When the grid is the midpoint grid of `frequency_grid` (G points, half-sample shifted) the cosine sums sum_i q_i cos(w_i tau) and the right-hand-side sums are discrete cosine or shifted-DFT transforms of length 2 G, computable by FFT in G log G for all lags at once, and the achieved response is the transform of the zero-padded taps. For an arbitrary user grid (the function accepts any frequencies in [0, pi]) a non-uniform FFT would be needed.
7. Appropriate: conditional. Worthwhile only when G is large compared with T on the midpoint grid; for small G and T, and wherever exact `math.fsum` sums matter, the direct sums are adequate.
8. Difficulty: medium. The FFT path applies only to a recognised grid and must reproduce the independent exact-rational test to its tolerance.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: Weighted sums on a non-uniform grid would no longer be sums over the same points; on the midpoint grid the transform route gives the same sums with rounding differences at the 1e-16 level, and the singular-matrix refusal threshold compares values whose last digits would change.

### `uncertis.measurement.dynamics.deconvolution_filter_design.filter_coefficient_uncertainty`
- Path: `src/uncertis/measurement/dynamics/deconvolution_filter_design.py`
- Read: full
1. Formulation: First-order propagation of the covariance S_theta of the sensor parameters to the filter taps: dg/dtheta_j = M^-1 dr/dtheta_j with dr_k/dtheta_j = -sum_i q_i Re(exp(j w_i k) D_i dlnH_i/dtheta_j), a direct sum over the grid for every tap and parameter; covariance J S_theta J'.
2. Time: O(width T G) for the right-hand-side derivatives (width = number of parameters, T taps, G grid points), then width triangular solves of cost T^2 each and the sandwich; the symmetric eigen-decomposition of the width x width covariance is used for the positive-semidefinite check.
3. Memory: O(T width + width G); no N x N matrix.
4. Stability: The covariance is checked for symmetry (1e-10 of its largest entry) and for positive semidefiniteness through its smallest eigenvalue; sums use `math.fsum`.
5. Evidence: `tests/test_deconvolution_filter_design.py` (independent oracle: Jacobians equal central differences of re-designed filters for rational and second-order sensors; covariance matches seeded re-designs and a whole-chain simulation).
6. Fourier route: As for `design_deconvolution_filter`: on the midpoint grid the sums over frequency are transforms that an FFT evaluates for all taps at once; on arbitrary grids none.
7. Appropriate: no. The width is small and the exact sums are validated against central differences.
8. Difficulty: medium. Same grid restriction as the design function.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: as for `design_deconvolution_filter`.

### `uncertis.measurement.dynamics.deconvolution_filter_design.input_error_budget`
- Path: `src/uncertis/measurement/dynamics/deconvolution_filter_design.py`
- Read: full
1. Formulation: Splits the error of the filtered input estimate into bias, noise, tap and cross terms: applies the FIR taps in valid mode through `fir_filter_covariance` (aperiodic convolution with zero boundary, dense covariance) and adds the cross term sum_kl (S_g)_kl (S_y)_(n-k, n-l) as a double sum over the taps for every output index.
2. Time: that of `fir_filter_covariance` (N^3 for the dense sandwich) plus O(M T^2) for the cross term, with M outputs and T taps.
3. Memory: N^2 for the covariance matrices.
4. Stability: Sums use `math.fsum`; the cross-term root is taken of the sum floored at zero; the same guards as `fir_filter_covariance`.
5. Evidence: `tests/test_deconvolution_filter_design.py` (independent oracle: the cross variance equals the explicit double sum; the budget parts add up; seeded-noise simulation reproduces the budget; noise variance equals sigma squared times the noise gain).
6. Fourier route: none beyond that of `fir_filter_covariance` (FFT convolution of the output vector only).
7. Appropriate: no. The result is dense covariance algebra and exactness matters.
8. Difficulty: high. Not a transform problem.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: none.


### `uncertis.measurement.dynamics.timing_uncertainty.spectral_derivative`
- Path: `src/uncertis/measurement/dynamics/timing_uncertainty.py`
- Read: full (with the private helpers `_spectrum` and `_signed_bins`)
1. Formulation: Derivative of a periodic band-limited real record by the Fourier multiplier: forward `dft` (negative sign, no scale), bin k multiplied by (2 pi i m / (N dt))^p with the signed bin index m (m = k for k <= N//2, k - N otherwise), inverse `idft`, real part; exact for a record with whole cycles and no content at the Nyquist bin, which is refused above 1e-9 of the largest bin for an even length.
2. Time: Two transforms of length N (forward and inverse): N log N for a power-of-two N, N^2 for any other N through the direct sum; plus N for the multiplier. The module documentation states the N^2 case.
3. Memory: O(N).
4. Stability: Not analysed beyond the Nyquist refusal; the multiplier grows as the p-th power of the frequency, so rounding in high bins is amplified (stated here as a property of the formula, not checked in the code).
5. Evidence: `tests/test_measurement_iir_cascade_timing.py` (closed form: orders 1 to 3 equal the analytic derivatives of a sum of sinusoids at 1e-10 of their scale for N = 32 and N = 30; refusals including the Nyquist case; use in exact-shift error propagation); `tests/test_timing_transient.py` (the derivative energy of a reference record).
6. Fourier route: general-length FFT through `dft` and `idft` for the non-power-of-two case (N = 30 appears in the tests); a real-input forward transform and real-output inverse would halve the work.
7. Appropriate: conditional. Yes for long records of non-power-of-two length; for short records the direct sum is exact and adequate.
8. Difficulty: low. Two transform calls and a bin-wise multiplier.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: The periodic boundary and the absence of padding are part of the definition (the derivative is exact only for whole cycles), so no padding may be introduced; rounding changes at the 1e-16 level for non-power-of-two N and is multiplied by the p-th power of the frequency in high bins.

### `uncertis.measurement.dynamics.timing_uncertainty.periodic_shift`
- Path: `src/uncertis/measurement/dynamics/timing_uncertainty.py`
- Read: full
1. Formulation: Samples x(t_n + shift) of a periodic band-limited record by the Fourier shift theorem: forward `dft`, bin with signed index m multiplied by exp(2 pi i m shift / N) (shift in sample spacings), inverse `idft`, real part; the Nyquist bin of an even length must carry no content (refused above 1e-9 of the largest bin).
2. Time: Two transforms of length N (N log N for a power-of-two N, N^2 otherwise) plus N complex exponentials for the phase factors.
3. Memory: O(N).
4. Stability: A fresh `cmath.exp` per bin; no accumulated phase recurrence.
5. Evidence: `tests/test_measurement_iir_cascade_timing.py` (closed form: shifted records of 32 and 30 samples equal the analytic signal at the shifted times to 1e-12; shifts compose and the zero shift is the identity; refusals); `tests/test_timing_transient.py` (use for shifted references and orthogonality of the shift).
6. Fourier route: general-length FFT through `dft` and `idft`; real-input forward and real-output inverse transforms.
7. Appropriate: conditional. As for `spectral_derivative`.
8. Difficulty: low. Two transform calls.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: periodic boundary required by the definition; no padding may be introduced; rounding at the 1e-16 level changes for non-power-of-two N.


### `uncertis.measurement.dynamics.timing_transient.band_limited_correlation`
- Path: `src/uncertis/measurement/dynamics/timing_transient.py`
- Read: partial — the helpers `_bins`, `_check_records`, `_coefficients`, `_eval`, `_grid_correlation`, `_refine` and the functions `band_limited_correlation`, `estimate_delay`, `fitted_gain` and `delay_gain_effect` were read; the step-response fitting and timing-effect functions earlier in the module were not read.
1. Formulation: The cross-correlation C(D) = sum_n y_n x(t_n - D) of a copy with the exact periodic band-limited interpolation of the reference, evaluated at one delay D (and optionally its first or second derivative) as C(D) = Re sum_k c_k (-i omega_k)^q exp(-i omega_k D) with c_k = conj(Y_k) X_k / N over the signed bins, Nyquist bin dropped; X and Y are forward transforms of the records (negative sign, no scale).
2. Time: Two `dft` calls of length N (N log N for a power-of-two N, N^2 otherwise) plus a direct O(N) sum over bins per evaluated delay.
3. Memory: O(N).
4. Stability: The sum over bins uses `math.fsum`; the reference is refused if it has content at the Nyquist bin above a tolerance or is identically zero.
5. Evidence: `tests/test_timing_transient.py` (independent oracle: at integer lags the correlation equals the brute-force circular sum, N = 64, to 1e-12 relative; derivatives equal central differences).
6. Fourier route: The transforms use `dft` and would gain from a general-length FFT; the per-delay evaluation is a direct DTFT-type sum at an arbitrary delay, for which an FFT gives the values on a regular lag grid only (see `estimate_delay`); a single delay is cheaper by the direct sum.
7. Appropriate: conditional. The N^2 transforms are the only part a general-length FFT would change; the delay evaluation should stay as it is.
8. Difficulty: low for the transforms.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: the correlation is the circular (periodic) one by definition, so no padding may be introduced; rounding at the 1e-16 level changes for non-power-of-two N.

### `uncertis.measurement.dynamics.timing_transient.estimate_delay`
- Path: `src/uncertis/measurement/dynamics/timing_transient.py`
- Read: partial — as for `band_limited_correlation`.
1. Formulation: Maximum-correlation delay of a noisy copy y_n = a x(t_n - D) + w_n against a periodic band-limited reference: the correlation C(D) is evaluated on m = oversample x N lags over one period by a direct sum over the retained bins, using one table of m angles with the exact index reduction (k j) mod m (this is an inverse DFT of length m of the zero-padded cross spectrum), the best lag is refined by safeguarded Newton or golden-section search on C, and the Fisher and curvature uncertainties follow from the energies of the reference and its derivative.
2. Time: Two `dft` calls of length N (N log N for a power-of-two N, N^2 otherwise); the lag grid costs m (N - 1) = about oversample x N^2 multiply-adds for the default oversample of 8, with no N log N branch; the refinement adds a bounded number of O(N) evaluations (up to 200 plus 20 iterations).
3. Memory: O(N + m).
4. Stability: Sums use `math.fsum` in the refinement and plain accumulation in the lag grid; refuses a non-positive fitted gain or a correlation without a positive maximum.
5. Evidence: `tests/test_timing_transient.py` (property: exact delays are recovered; independent oracle: the derivative energy equals that of `spectral_derivative`; statistical: seeded noise delay variance and coverage against the Fisher variance over 260 simulations; N = 64).
6. Fourier route: The lag grid is the inverse DFT of length m of the cross-spectrum placed at its signed bin positions, so a general-length FFT of length m (a power of two whenever N is) computes all m lags in m log m instead of oversample x N^2; the initial two transforms are those of `dft`; the refinement keeps the direct bin sum at non-grid delays.
7. Appropriate: yes. The lag grid is the dominant, quadratic cost, and the grid is exactly a DFT grid.
8. Difficulty: low. The mapping between the signed bins and the zero-padded spectrum and the oracle at integer lags already exist.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: The values on the lag grid are identical in exact arithmetic (periodic band-limited definition, spectrum zero-padded to length m, no leakage); rounding at the 1e-16 level changes the arg-max only if two grid values tie to rounding; the `oversample` argument keeps its meaning as the grid density.

### `uncertis.measurement.dynamics.timing_transient.fitted_gain`
- Path: `src/uncertis/measurement/dynamics/timing_transient.py`
- Read: partial — as for `band_limited_correlation`.
1. Formulation: Least-squares gain a(D) = C(D) / sum x^2 of the copy at a given delay, from the same band-limited correlation C(D) and the reference energy.
2. Time: Two `dft` calls of length N (N log N for a power-of-two N, N^2 otherwise) plus an O(N) sum.
3. Memory: O(N).
4. Stability: As for `band_limited_correlation`.
5. Evidence: `tests/test_timing_transient.py` (use in the gain-loss test, which compares with an exact expression for a wrong delay).
6. Fourier route: general-length FFT through `dft`.
7. Appropriate: conditional. As for `band_limited_correlation`.
8. Difficulty: low.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: as for `band_limited_correlation`.

### `uncertis.measurement.dynamics.timing_transient.delay_gain_effect`
- Path: `src/uncertis/measurement/dynamics/timing_transient.py`
- Read: partial — as for `band_limited_correlation`.
1. Formulation: Effect of an estimated delay on the fitted gain: from the power spectrum |X_k|^2 / N of the reference (obtained as c_k with copy = reference) it forms the energy of the reference and of its derivative and the loss factor sum |X_k|^2 exp(-omega_k^2 s^2 / 2) / sum |X_k|^2 for an independent delay error of standard deviation s.
2. Time: Two `dft` calls of length N on the same record (the reference is passed as both reference and copy, so the same transform is computed twice): N log N for a power-of-two N, N^2 otherwise; plus O(N).
3. Memory: O(N).
4. Stability: Sums use `math.fsum`; the Nyquist bin is excluded and its content refused above a tolerance.
5. Evidence: `tests/test_timing_transient.py` (closed form: the gain loss from a wrong delay is exact, N = 64).
6. Fourier route: general-length FFT through `dft`; real-input transform of the reference, computed once, since only the power spectrum is used.
7. Appropriate: conditional. As above; the duplicated transform is the only avoidable cost.
8. Difficulty: low.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: none beyond rounding at the 1e-16 level.


### `uncertis.measurement.dynamics.armax.cascade_frequency_response`
- Path: `src/uncertis/measurement/dynamics/armax.py`
- Read: partial — the function body and the section helper `_section_parts` were read; the section and cascade construction code elsewhere in the module was not.
1. Formulation: The response H(f) = prod_s N_s(z) / D_s(z) of a cascade of second-order sections on z^-1 = exp(-2 pi i f / fs) (negative sign, frequencies in hertz in [0, fs/2]), by Horner evaluation of each section, with magnitude, accumulated phase and, when a covariance of the 5 S coefficients is given, first-order standard errors from the analytic derivatives of the response (quadratic forms of the gradient with the covariance).
2. Time: O(F S) for F frequencies and S sections for the response; with a covariance, O(F (5 S)^2) for the quadratic forms.
3. Memory: O(F S) for the per-frequency parts; the covariance is held as a (5 S) x (5 S) list.
4. Stability: Phase is the sum of the phases of the section ratios, which avoids a branch cut of the product; refuses a zero denominator (a pole on the frequency) and, when a covariance is given, a zero response; the covariance is validated for symmetry and non-negative diagonal.
5. Evidence: `tests/test_measurement_armax.py` (independent oracle: the cascade equals a direct high-order polynomial evaluation; closed-form response at selected frequencies; Jacobian and covariance by finite differences of rebuilt cascades; unstable cascade flagged, not repaired), `tests/test_measurement_iir_cascade_timing.py` (use).
6. Fourier route: For a regular grid of F points on [0, fs/2] an FFT of the zero-padded numerator and denominator coefficients of each section (or of the expanded cascade) would evaluate the response in F log F; for a few frequencies or a few sections the direct evaluation is cheaper and keeps the exact derivative expressions.
7. Appropriate: no for the default use (an arbitrary frequency list with few sections); conditional for dense regular grids.
8. Difficulty: low for the response alone, medium with the derivatives, which are per-section rational expressions.
9. Consumers: none found inside `src/uncertis` apart from the re-export; exported from `uncertis.measurement`.
10. Assumption changes: The frequency list would have to be the transform grid (k fs / M); polynomial evaluation by FFT has rounding differences at the 1e-16 level, and the check for a pole exactly on a frequency (a zero denominator) would be evaluated on rounded values.


### `uncertis.measurement.dynamics.timing_calibration.sine_fit`
- Path: `src/uncertis/measurement/dynamics/timing_calibration.py`
- Read: partial — `sine_fit`, `sine_fit_gain` and the helpers `_design`, `_gain_matrix`, `_check_omegas`, `_polar` were read; the timing-effect and first-order calibration code later in the module was not, except `first_order_response`.
1. Formulation: Linear least-squares fit of c + sum_k (p_k sin(omega_k t) + q_k cos(omega_k t)) at known angular frequencies to samples at arbitrary times, through the normal equations (X'X)^-1 X' y on a dense N x m design matrix of sines and cosines; a Fourier-type fit with a real basis (no complex exponential, no uniform-grid assumption), reporting amplitudes R_k and phases atan2(q_k, p_k).
2. Time: O(N m) to build the design (one sine and one cosine per sample and frequency), O(N m^2) for X'X and O(m^3) for the inverse, with m = 2K + 1; the fit itself is a product of an m x N matrix with y.
3. Memory: O(N m) for the design and the gain matrix; no N x N matrix.
4. Stability: Normal equations are formed explicitly (squaring the condition number of the design); a rank-deficient design is refused; frequencies that coincide to 12 decimals are refused; products use `math.fsum` for the final sums.
5. Evidence: `tests/test_timing_calibration.py` (closed form: for whole periods the gain matrix equals its closed form; recovery of a signal and an offset; refusals), `tests/test_sine_fit_frequency.py` and `tests/test_reference_response_oe_order.py` (use).
6. Fourier route: For uniformly sampled records with whole periods at DFT-bin frequencies the design is orthogonal and the fit equals the corresponding DFT bins (the closed-form test); for arbitrary times the products X' y are non-uniform transforms (a non-uniform FFT) and X'X is not diagonal, so an FFT does not replace the least-squares solve.
7. Appropriate: no. The model is a least-squares fit at a few explicit frequencies, where exact normal equations are appropriate.
8. Difficulty: high for a general replacement; low only for the special orthogonal case.
9. Consumers: `sine_reference_response` in `dynamics/reference_response.py` and `fit_sine_unknown_frequency` in `dynamics/sine_fit_frequency.py` (start value); exported from `uncertis.measurement`.
10. Assumption changes: the least-squares model has no periodic boundary; a DFT-bin shortcut would assume whole periods and uniform times, and would otherwise differ by leakage.

### `uncertis.measurement.dynamics.timing_calibration.sine_fit_gain`
- Path: `src/uncertis/measurement/dynamics/timing_calibration.py`
- Read: partial — as for `sine_fit`.
1. Formulation: The m x N matrix L = (X'X)^-1 X' that maps samples to the sine-fit coefficients, the same dense design as `sine_fit`.
2. Time: O(N m) to build, O(N m^2 + m^3) to form and invert X'X, O(N m^2) for the product.
3. Memory: O(N m).
4. Stability: As for `sine_fit`.
5. Evidence: `tests/test_timing_calibration.py` (closed form for whole periods), `tests/test_reference_response_oe_order.py` (use).
6. Fourier route: as for `sine_fit`; none in general.
7. Appropriate: no.
8. Difficulty: high for a general replacement.
9. Consumers: `sine_reference_response` in `dynamics/reference_response.py`; exported from `uncertis.measurement`.
10. Assumption changes: as for `sine_fit`.

### `uncertis.measurement.dynamics.timing_calibration.first_order_response`
- Path: `src/uncertis/measurement/dynamics/timing_calibration.py`
- Read: full
1. Formulation: Steady-state gain g / sqrt(1 + (omega tau)^2) and phase -atan(omega tau) of the first-order response g / (1 + j omega tau) at one angular frequency; closed form.
2. Time: O(1).
3. Memory: O(1).
4. Stability: Refuses non-positive omega and negative tau; otherwise closed form.
5. Evidence: `tests/test_timing_calibration.py` (closed forms and inversion of the response by `first_order_parameters`).
6. Fourier route: none; closed form.
7. Appropriate: no.
8. Difficulty: not applicable.
9. Consumers: used inside `dynamics/timing_calibration.py` (the timing-effect code for a first-order calibration); exported from `uncertis.measurement`.
10. Assumption changes: none.

## Frequency-domain experiment design (`measurement/design/information`)


### `uncertis.measurement.design.information.frequency.ArmaNoise.autocovariance`
- Path: `src/uncertis/measurement/design/information/frequency.py`
- Read: full (method body)
1. Formulation: Autocovariances gamma_k = sigma^2 sum_j psi_j psi_(j+k) of a stationary ARMA process D(q) v = C(q) e at lags 0..lags-1, with psi the impulse response of C/D obtained by power-series long division and truncated once a run of consecutive terms falls below 1e-17 (at most 200000 terms); a correlation of the impulse response with itself, aperiodic, by direct sums.
2. Time: O(P (p + r)) for the P retained terms of the impulse response, plus O(lags x P) for the lag sums; there is no N log N branch.
3. Memory: O(P + lags).
4. Stability: Each lag sum uses `math.fsum`; the truncation threshold is absolute (1e-17); a response that does not decay within the term limit is refused.
5. Evidence: `tests/test_frequency_information.py` (closed form: AR(1) and ARMA(1,1) autocovariances; consistency: the spectrum is the transform of the autocovariance).
6. Fourier route: The lag sums are the aperiodic autocorrelation of the impulse response, which an FFT correlation of the zero-padded series (padding to at least 2 P - 1) computes for all lags in P log P; the long division itself is not a Fourier computation.
7. Appropriate: conditional. Useful when both P and the number of lags are large (long-memory noise with many lags); for typical short models the direct sums are exact and adequate.
8. Difficulty: low. A single separable correlation with closed-form oracles.
9. Consumers: `InputSpectrum.autocovariance`, `arma_input`, `InputSpectrum.sample`, `TransferFunctionModel.information` and `TransferFunctionModel.simulate` in the same file (through `_toeplitz_symmetric`). Exported from `uncertis.measurement.design` (class `ArmaNoise`), not from `uncertis.measurement`.
10. Assumption changes: Padding must keep the correlation aperiodic; the correctly rounded `math.fsum` lag sums would be replaced by FFT rounding of size proportional to the largest lag value, changing the autocovariances at the 1e-16 level and the dense information built from them.

### `uncertis.measurement.design.information.frequency.ArmaNoise.spectrum`
- Path: `src/uncertis/measurement/design/information/frequency.py`
- Read: full (method body, with `_poly_at`)
1. Formulation: Spectral density Phi(omega) = sigma^2 |C(e^(i omega))|^2 / |D(e^(i omega))|^2 at one angular frequency, with each polynomial evaluated as sum_k c_k exp(-i k omega) by direct sum.
2. Time: O(p + r) per frequency, one `cmath.exp` per coefficient.
3. Memory: O(1).
4. Stability: Direct complex sums; a zero of D on the unit circle is excluded by the constructor (roots on or outside the unit circle are refused).
5. Evidence: `tests/test_frequency_information.py` (consistency: the average of the spectrum times exp(i omega k) over a 4096-point uniform grid equals the autocovariance at lag k to 1e-12 relative).
6. Fourier route: At the uniform grid omega_m = 2 pi m / G an FFT of the zero-padded coefficient vectors gives both polynomials at all G points in G log G; for a single frequency no transform helps.
7. Appropriate: no for single-frequency calls; conditional for the grid evaluation inside `asymptotic_information`.
8. Difficulty: low. A padded transform of two short vectors.
9. Consumers: `InputSpectrum.spectral_average` and `TransferFunctionModel.asymptotic_information` in the same file. Exported from `uncertis.measurement.design`.
10. Assumption changes: only grid frequencies would be available; rounding at the 1e-16 level.

### `uncertis.measurement.design.information.frequency.InputSpectrum.autocovariance`
- Path: `src/uncertis/measurement/design/information/frequency.py`
- Read: full (method body)
1. Formulation: Autocovariance of the input at lags 0..lags-1: for filtered noise the ARMA autocovariance (see `ArmaNoise.autocovariance`); for a random-phase multisine (P / M) sum_m cos(omega_m k) over M angular-frequency lines, a cosine sum at arbitrary frequencies.
2. Time: Multisine: O(lags x M) with one `math.cos` per line and lag; filtered noise: as `ArmaNoise.autocovariance`.
3. Memory: O(lags).
4. Stability: The multisine sums use `math.fsum`.
5. Evidence: `tests/test_frequency_information.py` (property: input power and multisine second moment; sample moments of simulated multisines).
6. Fourier route: For a multisine whose lines lie on a regular grid the cosine sum is a (real) inverse transform of the line indicator; for arbitrary lines it is a non-uniform transform; the number of lines is small in the tested designs.
7. Appropriate: no. Few lines and exact sums.
8. Difficulty: low where lines are on a grid; medium otherwise.
9. Consumers: `TransferFunctionModel.information` and `InputSpectrum.sample` in the same file. Exported from `uncertis.measurement.design` (class `InputSpectrum`).
10. Assumption changes: none for the current sums.

### `uncertis.measurement.design.information.frequency.InputSpectrum.spectral_average`
- Path: `src/uncertis/measurement/design/information/frequency.py`
- Read: full (method body)
1. Formulation: (1/2 pi) integral of f(omega) Phi_u(omega) d omega over a full period, for filtered noise as the uniform average over `grid` points omega_m = 2 pi m / grid, m = 0..grid-1 (default 2048; the trapezoid rule on a full period, a sum on the DFT grid), and for a multisine as (P / M) sum_m f(omega_m); f is an arbitrary user-supplied function.
2. Time: O(grid) evaluations of f and of the noise spectrum; the cost is dominated by those evaluations, not by the summation.
3. Memory: O(1); the points are generated lazily.
4. Stability: `math.fsum` over the grid; the docstring states that the rule is exact up to a geometrically small error for analytic integrands, and the tests check this by doubling the grid.
5. Evidence: `tests/test_frequency_information.py` (the grid-doubling test of the frequency-domain information; closed-form comparisons).
6. Fourier route: None for the average itself, since f is an arbitrary function. The grid is a uniform DFT grid, so rational functions inside f (polynomial responses) could be evaluated for all grid points by FFT before averaging, which concerns the callers (`asymptotic_information`).
7. Appropriate: no for the average; see `asymptotic_information` for the evaluation of the integrand.
8. Difficulty: not applicable.
9. Consumers: `TransferFunctionModel.asymptotic_information` in the same file. Exported from `uncertis.measurement.design` (class `InputSpectrum`).
10. Assumption changes: none.

### `uncertis.measurement.design.information.frequency.InputSpectrum.sample`
- Path: `src/uncertis/measurement/design/information/frequency.py`
- Read: full (method body)
1. Formulation: Draws one input record: for filtered noise a Gaussian vector with the symmetric Toeplitz covariance of the input, by Cholesky factorisation of the dense T x T matrix; for a multisine sum_m sqrt(2 P / M) cos(omega_m t + phi_m) with independent uniform phases, evaluated sample by sample.
2. Time: Filtered noise: T^3 / 3 for the Cholesky factor plus T^2 for the product; multisine: O(T M) with one cosine per sample and line.
3. Memory: T^2 for the covariance matrix and its factor (filtered noise).
4. Stability: Cholesky refuses a matrix that is not positive definite; the products use `math.fsum`.
5. Evidence: `tests/test_frequency_information.py` (statistical: sample moments of simulated multisines; use in the score simulation tests with seeded generators).
6. Fourier route: A stationary Gaussian vector can be drawn by circulant embedding with FFTs in T log T; multisine samples on a regular time grid with lines at DFT frequencies are an inverse transform.
7. Appropriate: no. Seeded draws reproduce specific numbers in tests, and a different construction consumes the random stream differently; the T is small.
8. Difficulty: medium. The embedding must be positive semidefinite and the seeded results would change.
9. Consumers: `TransferFunctionModel.simulate` in the same file. Exported from `uncertis.measurement.design` (class `InputSpectrum`).
10. Assumption changes: The sample distribution is unchanged in exact arithmetic but the mapping from generator state to the draw would change, so seeded results are not reproduced bit for bit; circulant embedding requires a non-negative spectrum of the embedded sequence.

### `uncertis.measurement.design.information.frequency.TransferFunctionModel.information`
- Path: `src/uncertis/measurement/design/information/frequency.py`
- Read: full (method body, with `_series`, `_toeplitz_lower` and `_toeplitz_symmetric`)
1. Formulation: Exact Fisher information of one record of length T: I_ij = tr(S_w^-1 M_j S_u M_i') plus, for the ARX model, tr(S_w^-1 N_j S_w N_i'), where M_i and N_i are lower-triangular Toeplitz (causal convolution) matrices of impulse responses, S_u and S_w the symmetric Toeplitz covariances of the input and the noise; aperiodic, starts at rest. The convolutions are carried by dense matrices.
2. Time: One dense inverse of S_w (T^3) and, for each of the p parameters, two dense T x T products (T^3) and a triangular sum (T^2); about p T^3 overall.
3. Memory: About p T^2 for the Toeplitz matrices and their products.
4. Stability: Inverse by `inverse_spd`; sums by `math.fsum`; the information is symmetrised at the end; the docstring states agreement to 1e-10 with a dense Gaussian information of the stacked input and output.
5. Evidence: `tests/test_frequency_information.py` (independent oracle: the dense joint Gaussian information in four cases; closed form for an FIR case; symmetric positive-definiteness; growth with the horizon).
6. Fourier route: Toeplitz-matrix products can be applied by FFT convolution, and the Toeplitz inverse by Levinson or Gohberg-Semencul formulas, but the trace form is a dense matrix algebra expression; the asymptotic version (`asymptotic_information`) is the frequency-domain counterpart.
7. Appropriate: no. This is the exact finite-horizon quantity that the frequency-domain limit is checked against, and exactness matters more than speed.
8. Difficulty: high. Structured Toeplitz algebra rather than a transform.
9. Consumers: `convergence_gaps` and `rank_input_spectra` in the same file. Exported from `uncertis.measurement.design` (class `TransferFunctionModel`).
10. Assumption changes: The finite record starts at rest (aperiodic); a circulant (FFT) surrogate would impose a periodic boundary and a different information.

### `uncertis.measurement.design.information.frequency.TransferFunctionModel.asymptotic_information`
- Path: `src/uncertis/measurement/design/information/frequency.py`
- Read: full (method body, with `_responses`)
1. Formulation: Whittle-type information per sample, (1/2 pi) integral of Re(M_i conj M_j) Phi_u / Phi_w d omega (plus, for the ARX model, the noise-sensitivity term (1/2 pi) integral of Re(N_i conj N_j) d omega) with M_i and N_i the frequency responses of the parameter sensitivities, rational functions of z^-1 = exp(-i omega) built from the polynomials A and B; evaluated as a uniform average over `grid` points omega = 2 pi m / grid (default 2048), a sum on a DFT grid; for a multisine input only the lines are summed.
2. Time: For each of the p (p + 1) / 2 parameter pairs a pass over the grid, each point evaluating `_responses` (polynomials A and B by direct sums of exponentials, O(na + nb)) and `ArmaNoise.spectrum` (O(p + r)); the ARX noise term calls `_responses` twice per point and pair; so O(p^2 G (na + nb + p_noise + r)) overall, with the responses recomputed for every pair although they do not depend on it.
3. Memory: O(p^2) for the result; no per-grid storage.
4. Stability: `math.fsum` over the grid; refuses a denominator with a root on or outside the unit circle and a grid below 16.
5. Evidence: `tests/test_frequency_information.py` (property and independent oracle: the exact information divided by T converges to it as T grows for ARX, output-error with a multisine and with white input; grid doubling leaves the value unchanged).
6. Fourier route: The grid is exactly a DFT grid, so an FFT of the zero-padded coefficient vectors of A, B and the noise polynomials yields them at all G points in G log G once, after which the p^2 pair products are O(G) each; this changes the cost from p^2 G (n) to about p^2 G + G log G.
7. Appropriate: yes. The sum is over the DFT grid, the polynomials are short, and the recomputation per pair is the avoidable cost.
8. Difficulty: low. The grid and the formula stay as they are; only the evaluation of the three polynomials is replaced.
9. Consumers: `convergence_gaps` and `rank_input_spectra` in the same file. Exported from `uncertis.measurement.design` (class `TransferFunctionModel`).
10. Assumption changes: none for the definition (same grid, same average); values change at the 1e-16 level, and the grid argument would have to remain a transform length (any length is allowed by a general-length FFT).

### `uncertis.measurement.design.information.frequency.TransferFunctionModel.simulate`
- Path: `src/uncertis/measurement/design/information/frequency.py`
- Read: full (method body)
1. Formulation: One simulated input and output record: the input from `InputSpectrum.sample`, stationary ARMA noise drawn as a Gaussian vector with the dense symmetric Toeplitz covariance of the noise by Cholesky factorisation, and the output from the difference equation by direct recursion (`_lfilter`), with the noise entering the equation error (ARX) or added to the output.
2. Time: T^3 / 3 for the Cholesky factorisation of the noise covariance, T^2 for the noise product, and O(T (na + nb)) for the recursion.
3. Memory: T^2.
4. Stability: Cholesky refuses an indefinite matrix; the recursion starts from rest.
5. Evidence: `tests/test_frequency_information.py` (property: record lengths and finiteness of the residual of a simulated record; the score simulation test uses seeded simulated records to check the mean and covariance of the score).
6. Fourier route: As for `InputSpectrum.sample`: circulant embedding for the noise; the filtering is a causal difference equation, not a convolution requiring a transform.
7. Appropriate: no.
8. Difficulty: medium.
9. Consumers: none found inside `src/uncertis` apart from the class itself; exported from `uncertis.measurement.design` (class `TransferFunctionModel`).
10. Assumption changes: as for `InputSpectrum.sample`.

## Toeplitz, circulant and structured covariance

### `uncertis.measurement.inference.structured_covariance.SymmetricToeplitz`
- Path: `src/uncertis/measurement/inference/structured_covariance.py`
- Read: full (class body: `apply`, `_levinson`, `solve`, `log_det`, `diagonal`, `to_dense`; the module docstring was not read)
1. Formulation: symmetric Toeplitz covariance `T_ij = t_|i-j|` given by its first column; `apply` returns `T v`, `solve` returns `T^-1 v` by the Levinson recursion on the normalised sequence `t/t_0`, and `log_det` returns `n log t_0 + sum_k log v_k` with `v_k` the cumulative product of `1 - a_k^2` over the reflection coefficients.
2. Time: `apply` is O(n^2) (one `math.fsum` of n products per output entry); `solve` and `log_det` are O(n^2) (Levinson loop, with O(k) list rebuilds and `fsum` sums at step k); `log_det` runs the full recursion with a zero right-hand side and caches the result.
3. Memory: O(n) for `apply`, `solve` and `log_det`; `to_dense` builds an n x n tuple of tuples.
4. Stability: `t_0 > 0` and finiteness are checked at construction; positive definiteness is tested only through the reflection coefficient (`abs(alpha) >= 1 - 1e-14` raises `ValueError`); products and inner sums use `math.fsum`; no regularisation or pivoting is applied; accuracy for ill-conditioned `T` is not analysed in the code.
5. Evidence: `tests/test_measurement_research_estimators_covariance.py` (independent oracle: dense Cholesky solve, product and log-determinant at 1e-10; closed form: AR(1) determinant and tridiagonal inverse; refusal of non-positive-definite, empty, zero and non-finite input).
6. Fourier route: FFT matrix-vector product through embedding of `T` in a circulant of order at least `2n - 1` (first column `t_0..t_{n-1}, t_{n-2}..t_1`, padded as needed); a circulant preconditioner for conjugate-gradient solves; Levinson remains the exact solve.
7. Appropriate: conditional for `apply` (useful for large n or repeated products, for example inside `covariance_trace_estimate`, but the result is no longer the compensated `fsum` value); no for `solve` and `log_det` when an exact direct answer is required, since an FFT route would make them iterative.
8. Difficulty: low for an FFT `apply` (one embedding and three transforms of padded length); medium for an iterative preconditioned solve with a stated stopping rule.
9. Consumers: no caller inside `src/uncertis` apart from the re-export in `src/uncertis/measurement/__init__.py` (`SymmetricToeplitz` is in its `__all__`); `StructuredCovariance` consumers `goal_variance`, `covariance_trace_estimate` and `exact_trace` are in the same module.
10. Assumption changes: an FFT product changes the result from a compensated sum to transform rounding (not bit-identical); the circulant embedding for the product is exact in exact arithmetic and needs no positive-semidefiniteness of the embedding; a circulant used as preconditioner or as an approximate solve would replace the exact solution by an iterative one with a tolerance.

### `uncertis.measurement.inference.structured_covariance.BlockDiagonalMatrix`
- Path: `src/uncertis/measurement/inference/structured_covariance.py`
- Read: full
1. Formulation: block-diagonal covariance `diag(B_1, ..., B_k)`; `apply` multiplies each block, `solve` uses the Cholesky factor of each block, `log_det` is `sum_k 2 sum_i log L_k[i][i]`.
2. Time: construction costs the sum of dense Cholesky factorisations O(sum_k m_k^3); `apply` and `solve` cost O(sum_k m_k^2); `log_det` is O(n).
3. Memory: stores the blocks and their factors, O(sum_k m_k^2); `to_dense` builds an n x n matrix.
4. Stability: symmetry checked to `1e-12` relative to the largest block entry; non-positive-definite blocks are refused by `cholesky`; products use `math.fsum`.
5. Evidence: `tests/test_measurement_research_estimators_covariance.py` (independent oracle: dense Cholesky of `to_dense` for solve, log-determinant and product; sum-over-blocks identity for `goal_variance`; refusals).
6. Fourier route: none; the blocks are arbitrary dense symmetric matrices. A block that is itself Toeplitz would be a case for the `SymmetricToeplitz` route, but the class accepts only dense blocks.
7. Appropriate: no, the blocks carry no stationarity or regular-grid structure that a transform could use.
8. Difficulty: not applicable.
9. Consumers: no caller inside `src/uncertis` apart from the export in `src/uncertis/measurement/__init__.py` (in `__all__`).
10. Assumption changes: none.

### `uncertis.measurement.inference.structured_covariance.goal_variance`
- Path: `src/uncertis/measurement/inference/structured_covariance.py`
- Read: full
1. Formulation: `g' Sigma g` computed as the inner product of `g` with `covariance.apply(g)`, summed with `math.fsum`.
2. Time: one `apply` plus O(n); for `SymmetricToeplitz` this is O(n^2), for `BlockDiagonalMatrix` O(sum_k m_k^2).
3. Memory: O(n) beyond the cost of `apply`.
4. Stability: exact-sum accumulation of the final inner product; no further guard beyond `_vector` (length and finiteness).
5. Evidence: `tests/test_measurement_research_estimators_covariance.py` (independent oracle: dense quadratic form; closed form: variance of the mean of an AR(1) series for the Toeplitz case; refusal of a wrong-length goal).
6. Fourier route: inherits the FFT product of `SymmetricToeplitz.apply`; for a fixed goal that is a constant vector the quantity is the sum of the Toeplitz matrix entries, which is a weighted sum of the first column and needs no transform.
7. Appropriate: conditional, only through the covariance object passed in.
8. Difficulty: low once `apply` has an FFT route; nothing to change in this function itself.
9. Consumers: no caller inside `src/uncertis` apart from the export in `src/uncertis/measurement/__init__.py`; other symbols named `goal_variance` in `src/uncertis/measurement/design` and `src/uncertis/workflow` are unrelated fields and criteria.
10. Assumption changes: the value would inherit the rounding of the FFT product (not bit-identical to the `fsum` result).

### `uncertis.measurement.inference.structured_covariance.covariance_trace_estimate`
- Path: `src/uncertis/measurement/inference/structured_covariance.py`
- Read: full (the delegate `hutchinson_trace` was read only by signature; one `matvec` per Rademacher probe is stated in its docstring and was not verified in the loop)
1. Formulation: Hutchinson estimator `(1/s) sum_k z_k' M z_k` of `tr(Sigma)` (M = `apply`) or `tr(Sigma^-1)` (M = `solve`) with Rademacher probes, with the sample standard error of the probe values.
2. Time: `probes` calls of `apply` or `solve`; for a Toeplitz covariance O(probes n^2).
3. Memory: O(n + probes).
4. Stability: the standard error covers probe sampling only; no check that the structure is symmetric positive definite beyond what `apply` or `solve` raises.
5. Evidence: `tests/test_measurement_research_estimators_covariance.py` (independent oracle: exact traces from dense matrices; statistical property: estimate within sample standard errors and about 95 percent coverage by seeded replication).
6. Fourier route: the loop is a consumer of `apply`; an FFT `apply` of `SymmetricToeplitz` would reduce each probe to transform cost. For a stationary covariance the trace itself is `n t_0` and needs no transform.
7. Appropriate: conditional, only for kind `"precision"` or for non-diagonal-constant structures; for `"covariance"` with a Toeplitz matrix the exact trace is `n t_0`.
8. Difficulty: low (no change to this function).
9. Consumers: no caller inside `src/uncertis` apart from the export in `src/uncertis/measurement/__init__.py`.
10. Assumption changes: probe values would change by transform rounding; seeded results are not bit-identical.

### `uncertis.measurement.inference.structured_covariance.exact_trace`
- Path: `src/uncertis/measurement/inference/structured_covariance.py`
- Read: full
1. Formulation: `tr(Sigma)` as the sum of `diagonal()`; `tr(Sigma^-1)` as the sum over i of `(Sigma^-1 e_i)_i` from n solves.
2. Time: O(n) for kind `"covariance"`; n calls of `solve` for `"precision"`, which is O(n^3) for `SymmetricToeplitz`.
3. Memory: O(n).
4. Stability: exact-sum accumulation; no guard beyond the structure's own refusals.
5. Evidence: `tests/test_measurement_research_estimators_covariance.py` (independent oracle: dense diagonal and dense inverse; Toeplitz precision trace against `covariance_trace_estimate`); `tests/test_inverse_study.py` defines a local variable of the same name and does not call this function.
6. Fourier route: none for the covariance trace; a Toeplitz precision trace is a Toeplitz-inverse question and not a transform question.
7. Appropriate: no for a Fourier route.
8. Difficulty: not applicable.
9. Consumers: no caller inside `src/uncertis` apart from the export in `src/uncertis/measurement/__init__.py`.
10. Assumption changes: none.

### `uncertis.measurement.design.information.frequency.ArmaNoise`
- Path: `src/uncertis/measurement/design/information/frequency.py`
- Read: full (class body: `__post_init__`, `autocovariance`, `spectrum`)
1. Formulation: causal ARMA noise with autoregressive polynomial `1 + ar_1 z^-1 + ...`, moving-average polynomial `1 + ma_1 z^-1 + ...` and variance sigma^2; `autocovariance(lags)` returns `sigma^2 sum_j psi_j psi_{j+k}` from the impulse response `psi` of `C/D`, and `spectrum(omega)` returns `sigma^2 |C|^2 / |D|^2`.
2. Time: the impulse response recursion is O(L p) with L the number of terms until the response is below `1e-17` for `p + q + 2` consecutive terms (capped at `_MAX_SERIES` = 200000); the autocovariance sums are O(lags L); `spectrum` is O(p + q) per frequency.
3. Memory: O(L) for the impulse response and O(lags) for the output.
4. Stability: stability of both polynomials is checked at construction by a Schur-Cohn step-down (`_check_stable`); the impulse response is truncated by an absolute threshold; each lag sum uses `math.fsum`.
5. Evidence: `tests/test_frequency_information.py` (closed forms: AR(1) and ARMA(1,1) autocovariances; the spectrum checked as the transform of the autocovariance).
6. Fourier route: FFT autocovariance from the sampled spectrum, `gamma_k = (1/N) sum_m Phi(omega_m) exp(i omega_m k)` on a grid of N points, which yields the periodised autocovariance `sum_r gamma_{k + rN}`; also FFT autocorrelation of the truncated impulse response.
7. Appropriate: conditional, since the exact `psi` recursion is already O(L p) and the lag sums are short for the lag counts used; the grid route would add an aliasing error unless N is large relative to the decay length.
8. Difficulty: low for the sampled-spectrum route, medium to bound the aliasing error.
9. Consumers: `InputSpectrum.autocovariance` and `TransferFunctionModel` methods in the same module; `ArmaNoise` is re-exported in `src/uncertis/measurement/design/__init__.py` (in `__all__`).
10. Assumption changes: the result would change from truncated-series exact to periodised-approximate (aliasing of order `gamma_{k+N}`), and from compensated sums to transform rounding.

### `uncertis.measurement.design.information.frequency.InputSpectrum`
- Path: `src/uncertis/measurement/design/information/frequency.py`
- Read: full (class body: `autocovariance`, `spectral_average`, `sample`)
1. Formulation: input law as filtered ARMA noise or as a random-phase multisine; `autocovariance` gives the ARMA autocovariance or `(P/M) sum_m cos(omega_m k)`; `spectral_average(f, grid)` is the periodic trapezoid sum `(1/grid) sum_m f(omega_m) Phi(omega_m)` on `omega_m = 2 pi m / grid` for noise, or `(P/M) sum f(omega_m)` for a multisine; `sample(horizon, rng)` draws a Gaussian vector by Cholesky of the dense Toeplitz autocovariance (noise) or a sum of cosines with random phases (multisine).
2. Time: multisine `autocovariance` is O(lags M); `spectral_average` is O(grid (cost of f + O(p + q))); noise `sample` is O(T^3) for the dense Cholesky plus O(T^2) for the product; multisine `sample` is O(T M).
3. Memory: noise `sample` builds a dense T x T Toeplitz matrix and its factor, O(T^2); the other methods use O(lags) or O(1).
4. Stability: Cholesky refusal of a non-positive-definite matrix is inherited from `numerics.linalg.cholesky`; sums use `math.fsum`; the quadrature accuracy is stated in the docstring as geometric for analytic integrands and was checked by grid doubling in tests.
5. Evidence: `tests/test_frequency_information.py` (multisine moment and sample-moment tests; grid-doubling test of the spectral average).
6. Fourier route: circulant-embedding sampling of a stationary Gaussian vector from the autocovariance (order `2T - 2` or larger embedding, FFT of its first column gives the eigenvalues); FFT autocovariance from the sampled spectrum for the multisine and noise cases; the sum in `spectral_average` is already a uniform-grid sum and needs no transform unless the same grid is reused for many functions.
7. Appropriate: conditional for `sample` (replaces an O(T^3) factorisation by O(T log T) per draw, but the embedding must be positive semidefinite and the draw sequence changes); no for `spectral_average` (a single sum of evaluations of an arbitrary function).
8. Difficulty: medium for circulant-embedding sampling (embedding positive semidefiniteness must be checked and handled).
9. Consumers: `TransferFunctionModel.information`, `asymptotic_information`, `simulate` in the same module; exported in `src/uncertis/measurement/design/__init__.py`.
10. Assumption changes: embedding sampling gives the same law only if the embedding is positive semidefinite; otherwise it is refused or approximate; seeded draws would differ from the current Cholesky draws; trapezoid sums are unchanged.

### `uncertis.measurement.design.information.frequency.TransferFunctionModel.information`
- Path: `src/uncertis/measurement/design/information/frequency.py`
- Read: full
1. Formulation: exact Fisher information of one record, `I_ij = tr(S_w^-1 M_j S_u M_i')` plus for ARX `tr(S_w^-1 N_j S_w N_i')`, with `S_u`, `S_w` dense symmetric Toeplitz covariances of order T and `M_i`, `N_i` dense lower-triangular Toeplitz matrices of impulse-response sensitivities.
2. Time: O(p T^3) from two dense T x T products per parameter plus `inverse_spd(sigma_w)`; accumulation O(p^2 T^2).
3. Memory: O(p T^2) (p dense lower-triangular matrices and their products).
4. Stability: dense `inverse_spd` of the noise Toeplitz matrix; the result is symmetrised; no conditioning check beyond the refusals of `inverse_spd`.
5. Evidence: `tests/test_frequency_information.py` (`ExactInformationTests`: dense joint-Gaussian construction as independent oracle, a closed FIR case, monotone growth with the horizon).
6. Fourier route: block-Toeplitz convolution (products with `M_i` as FFT convolutions of the impulse response) and Toeplitz solves with `S_w` by Levinson or by an FFT product inside conjugate gradient; the asymptotic version already replaces the traces by spectral integrals.
7. Appropriate: conditional; for moderate T the dense route is the oracle that the asymptotic form is checked against, and replacing it would make it approximate or iterative.
8. Difficulty: high (the trace needs `S_w^-1` applied to p T columns or a stochastic trace).
9. Consumers: `convergence_gaps` and `rank_input_spectra` in the same module; exported through `TransferFunctionModel` in `src/uncertis/measurement/design/__init__.py`.
10. Assumption changes: an iterative or stochastic trace changes the exact value to an estimate with a tolerance or standard error; the zero initial condition (lower-triangular, record from rest) must be kept, so convolutions must be linear (zero-padded), not circular.

### `uncertis.measurement.design.information.frequency.TransferFunctionModel.asymptotic_information`
- Path: `src/uncertis/measurement/design/information/frequency.py`
- Read: full
1. Formulation: Whittle-type limit of the information per sample, `I/T` as a spectral average over the input spectrum of products of frequency responses of the parameter sensitivities (plus the noise term for ARX), by a periodic trapezoid rule on `grid` frequencies.
2. Time: O(p^2 grid (order + cost of the spectrum)) because the frequency responses are recomputed for every pair (i, j) and every grid point.
3. Memory: O(p^2) output; no dense matrices.
4. Stability: trapezoid rule on a full period (geometric convergence for analytic integrands); denominator stability checked by `_check_stable`; grid below 16 is refused.
5. Evidence: `tests/test_frequency_information.py` (grid-doubling test; convergence of the exact information toward the asymptotic one for ARX and OE cases).
6. Fourier route: none for the evaluation of a response at a grid frequency (a rational function, not a transform of data); the sums are Riemann sums of rational functions, so an FFT of the impulse response on the same grid could replace the repeated pointwise evaluations only for the impulse-response form.
7. Appropriate: no; the pointwise evaluation of a rational frequency response is exact and cheap, and an FFT of a truncated impulse response would add truncation error.
8. Difficulty: not applicable.
9. Consumers: `convergence_gaps`, `rank_input_spectra` in the same module.
10. Assumption changes: none.

### `uncertis.measurement.design.information.frequency.TransferFunctionModel.log_likelihood`
- Path: `src/uncertis/measurement/design/information/frequency.py`
- Read: full
1. Formulation: Gaussian log-density of `y` given `u`, `-1/2 (T ln 2 pi + ln det S_w + eps' S_w^-1 eps)` with `S_w` the dense Toeplitz autocovariance of the noise and `eps` the residual from the difference equation.
2. Time: O(T^3) (dense Cholesky and `inverse_spd` of `S_w`) plus O(T^2) for the quadratic form; the residual by `_lfilter` is O(T (na + nb)).
3. Memory: O(T^2) (dense `S_w`, its Cholesky factor and its inverse).
4. Stability: the log-determinant comes from the Cholesky diagonal; the quadratic form uses the explicit inverse (`inverse_spd`) with `math.fsum`; no conditioning diagnostic.
5. Evidence: `tests/test_frequency_information.py` (`ScoreTests`: finite differences of the log-likelihood and seeded simulation of the score mean and covariance).
6. Fourier route: Toeplitz solve and log-determinant by Levinson (O(T^2), exact), or whittle approximation by the periodogram; the exact quantity does not need a transform.
7. Appropriate: conditional; the Levinson route (already in `SymmetricToeplitz`) is the exact alternative; the Whittle likelihood would be an approximation that changes the value.
8. Difficulty: low for reuse of `SymmetricToeplitz.solve` and `log_det`; high for a Whittle replacement with an error statement.
9. Consumers: no caller inside `src/uncertis` outside this module.
10. Assumption changes: a Whittle likelihood assumes a long stationary record and replaces exact finite-T Toeplitz structure by its circulant limit (not equal at finite T).

### `uncertis.measurement.design.information.frequency.TransferFunctionModel.score`
- Path: `src/uncertis/measurement/design/information/frequency.py`
- Read: full
1. Formulation: `-(d_i eps)' S_w^-1 eps` for every parameter, with `S_w` the dense noise Toeplitz covariance.
2. Time: O(T^3) from `inverse_spd`, O(T^2) for `S_w^-1 eps`, O(p T) for the dot products.
3. Memory: O(T^2).
4. Stability: explicit inverse of a dense matrix; no conditioning diagnostic.
5. Evidence: `tests/test_frequency_information.py` (finite differences of the log-likelihood; seeded simulation).
6. Fourier route: only the Toeplitz solve (`S_w^-1 eps`) by Levinson; no transform needed.
7. Appropriate: no for a Fourier route; yes for a Levinson solve (exact).
8. Difficulty: low (replace the dense inverse by one Toeplitz solve).
9. Consumers: no caller inside `src/uncertis` outside this module.
10. Assumption changes: none for Levinson; the dense inverse and Levinson solution agree only to rounding.

### `uncertis.measurement.design.information.frequency.TransferFunctionModel.simulate`
- Path: `src/uncertis/measurement/design/information/frequency.py`
- Read: full
1. Formulation: draws the input from `InputSpectrum.sample`, draws noise `w = L z` with `L` the Cholesky factor of the dense Toeplitz autocovariance, and generates `y` by the ARX or output-error difference equation.
2. Time: O(T^3) for the Cholesky factor plus O(T^2) for the product; the filter is O(T (na + nb)).
3. Memory: O(T^2).
4. Stability: Cholesky refusal inherited from `numerics.linalg.cholesky`.
5. Evidence: `tests/test_frequency_information.py` (seeded simulation used to check the score and the information).
6. Fourier route: circulant-embedding sampling of the stationary noise vector (see `InputSpectrum`).
7. Appropriate: conditional; embedding must be positive semidefinite for the same law, and seeded draws would change.
8. Difficulty: medium.
9. Consumers: no caller inside `src/uncertis` outside this module.
10. Assumption changes: same as `InputSpectrum.sample`.

### `uncertis.measurement.inference.correlation_builders.exponential_correlation`
- Path: `src/uncertis/measurement/inference/correlation_builders.py`
- Read: full (function body; `exponential_decay_covariance` and `ar1_index_covariance` read as wrappers around `_scale`)
1. Formulation: `C_ik = exp(-||x_i - x_k|| / ell)` for positions of any dimension, with unit diagonal.
2. Time: O(N^2 d) kernel evaluations.
3. Memory: dense N x N.
4. Stability: finite and positive length scale required; no positive-definiteness test in this function (the test is in `_scale` by Cholesky for the covariance wrappers).
5. Evidence: `tests/test_measurement_augmented_correlation.py` (compares the builder with explicit element formulas and with `ar1_correlation` at equal spacing), `tests/test_measurement_cubature7_nonstationary.py` and `tests/test_measurement_reverting_trend_gibbs_matern.py` (use it as an input; assertions not inspected).
6. Fourier route: for positions on a regular one-dimensional grid the matrix is symmetric Toeplitz with first column `exp(-k h / ell)`, which is covered by the `SymmetricToeplitz` route and by circulant embedding; in higher dimensions on a regular grid it is block-Toeplitz with Toeplitz blocks.
7. Appropriate: no for irregular positions (the matrix is not Toeplitz); conditional for regular grids.
8. Difficulty: low for a one-dimensional regular grid (detect uniform spacing); medium for multi-dimensional grids.
9. Consumers: `exponential_decay_covariance` in the same module; exported in `__all__` of `src/uncertis/measurement/__init__.py`.
10. Assumption changes: grid regularity required; the dense builder would no longer be needed on that path.

### `uncertis.measurement.inference.correlation_builders.ar1_correlation`
- Path: `src/uncertis/measurement/inference/correlation_builders.py`
- Read: full
1. Formulation: `C_ik = phi^|t_i - t_k|` with `t_i = i` by default or the given integer indices.
2. Time: O(N^2) power evaluations.
3. Memory: dense N x N.
4. Stability: `-1 < phi < 1` and finiteness required; `phi ** abs(...)` has no guard against underflow.
5. Evidence: `tests/test_measurement_augmented_correlation.py` (compares the builder with explicit element formulas; the gapped-index case against a submatrix of the full matrix).
6. Fourier route: the default case is symmetric Toeplitz with first column `phi^k` (its inverse is tridiagonal, so no transform is needed for solves); circulant embedding applies to products and sampling; the case with missing indices is a submatrix of a Toeplitz matrix.
7. Appropriate: conditional for products at large N; no for solves (closed-form tridiagonal inverse).
8. Difficulty: low.
9. Consumers: `ar1_index_covariance` in the same module; exported in `__all__` of `src/uncertis/measurement/__init__.py`.
10. Assumption changes: embedding uses the regular default index; with missing indices the matrix is a row/column selection of the Toeplitz matrix and a transform would need zero-padding with a selection operator.

### `uncertis.measurement.inference.correlation_builders.exponential_decay_covariance`
- Path: `src/uncertis/measurement/inference/correlation_builders.py`
- Read: full
1. Formulation: `Sigma_ik = sigma_i sigma_k exp(-||x_i - x_k|| / ell) + delta_ik v_i`, built through `_scale` as `D C D + diag(v)` and checked by a dense Cholesky.
2. Time: O(N^2 d) plus O(N^3) for the positive-definiteness check.
3. Memory: dense N x N plus the Cholesky factor.
4. Stability: the only positive-definiteness test is the Cholesky success; the error message names the cause.
5. Evidence: `tests/test_measurement_augmented_correlation.py` (same test module as the correlation builders; individual assertions not inspected).
6. Fourier route: Toeplitz only when positions are regular, `sigma_i` is constant and `v_i` is constant; otherwise none.
7. Appropriate: no in general (per-reading standard deviations break stationarity); conditional for the constant case.
8. Difficulty: low for the constant case.
9. Consumers: no caller inside `src/uncertis` beyond the package export.
10. Assumption changes: stationarity and equal variances required.

### `uncertis.measurement.inference.correlation_builders.ar1_index_covariance`
- Path: `src/uncertis/measurement/inference/correlation_builders.py`
- Read: full
1. Formulation: `Sigma_ik = sigma_i sigma_k phi^|t_i - t_k| + delta_ik v_i`, built through `_scale`.
2. Time: O(N^2) plus O(N^3) for the Cholesky check.
3. Memory: dense N x N.
4. Stability: as for `exponential_decay_covariance`.
5. Evidence: `tests/test_measurement_augmented_correlation.py` (same test module as the correlation builders; individual assertions not inspected).
6. Fourier route: symmetric Toeplitz (with a tridiagonal inverse) only for constant `sigma_i`, constant `v_i` and default indices; otherwise none.
7. Appropriate: no in general; conditional for the constant case.
8. Difficulty: low for the constant case.
9. Consumers: no caller inside `src/uncertis` beyond the package export.
10. Assumption changes: stationarity required.

### `uncertis.measurement.design.metrology.joint_calibration.lagged_modal_information_spectral`
- Path: `src/uncertis/measurement/design/metrology/joint_calibration.py`
- Read: partial (the function body and its closed-form partner `lagged_modal_information` were read; the surrounding module was not)
1. Formulation: the same information as the closed form `lagged_modal_information`, computed as a periodic trapezoid sum over `points` roots of unity of `Re(g_a conj(g_c))` with `g(w) = (1 - lag) / ((1 - mode w)(1 - lag w))`, divided by `points * noise_variance`.
2. Time: O(points) with one `cmath.exp` per point.
3. Memory: O(1).
4. Stability: `_mode_arguments` refuses lag outside `[0, 1)`, modes with magnitude at least one, equal modes (to 1e-9) and non-positive noise; `points` is at least 16; the docstring states geometric convergence of the periodic trapezoid rule.
5. Evidence: `tests/test_design_measurement_research.py` (comparison of the spectral and closed-form values; refusal for too few points).
6. Fourier route: none; the sum is a scalar mean of a rational function at roots of unity, a quadrature rather than a transform of a data vector.
7. Appropriate: no, the closed form exists and is the oracle.
8. Difficulty: not applicable.
9. Consumers: no caller inside `src/uncertis` beyond the export in `src/uncertis/measurement/design/__init__.py` (in `__all__`).
10. Assumption changes: none.

## Linear operators, convolution and matrix-free solvers

### `uncertis.numerics.linalg.operators.LinearOperator`
- Path: `src/uncertis/numerics/linalg/operators.py`
- Read: full (protocol definition)
1. Formulation: runtime-checkable protocol of a real linear map `A: R^n -> R^m` with `shape = (m, n)`, `matvec(x) = A x` and `rmatvec(y) = A' y`; the adjoint identity `y'(A x) = (A'y)'x` is the contract.
2. Time: not applicable (interface).
3. Memory: not applicable.
4. Stability: not applicable; the contract is checked per implementation by `adjoint_test`.
5. Evidence: `tests/test_linalg_operators_krylov.py` and `tests/test_math_infra_contracts.py` exercise the contract through `adjoint_test` and `materialize` for concrete operators (dense-matrix oracle).
6. Fourier route: a Toeplitz, circulant or convolution operator that implements `shape`, `matvec` and `rmatvec` would be accepted by every consumer of this protocol.
7. Appropriate: yes as the attachment point; the protocol makes no assumption about the representation.
8. Difficulty: low.
9. Consumers: used throughout `src/uncertis/inverse`, `src/uncertis/numerics/linalg` and `src/uncertis/measurement`; exported from `src/uncertis/numerics/linalg/__init__.py`.
10. Assumption changes: an operator implemented by transforms must still return finite values and satisfy the adjoint identity to the tolerance of `adjoint_test` (default `1e-12`).

### `uncertis.numerics.linalg.operators.OperatorBase`
- Path: `src/uncertis/numerics/linalg/operators.py`
- Read: partial (`__init__`, `matvec`, `rmatvec`, `transpose` and the `_forward` / `_transpose` contract read; the private dispatch helpers were not)
1. Formulation: base class whose `matvec` validates the input (length, finiteness, real entries), calls `_forward`, and validates the output; `rmatvec` does the same with `_transpose`; subclasses implement `_forward` and `_transpose` on validated tuples.
2. Time: O(n) validation per call plus the subclass cost.
3. Memory: O(m + n) per call beyond the subclass.
4. Stability: finiteness is enforced on input and on output; no accuracy statement.
5. Evidence: `tests/test_assurance_cov_linalg_operators.py`, `tests/test_sparse_blocks_preconditioners.py`, `tests/test_hot_path_equivalence_wave4.py` and `tests/test_hot_path_equivalence_wave5.py` (the last two compare with frozen reference implementations bit for bit).
6. Fourier route: a subclass whose `_forward` and `_transpose` are FFT products (for example a circulant, Toeplitz or block-Toeplitz operator) would reuse the validation and the `transpose()` wrapper.
7. Appropriate: yes as the attachment point.
8. Difficulty: low.
9. Consumers: subclasses in `src/uncertis/inverse`, `src/uncertis/numerics/linalg`, `src/uncertis/numerics/implicit`; exported from `src/uncertis/numerics/linalg/__init__.py`.
10. Assumption changes: the equivalence tests pin existing operators bit for bit; a transform-based operator would be a new class and would not be bit-identical to a direct one.

### `uncertis.numerics.linalg.operators.Convolution1DOperator`
- Path: `src/uncertis/numerics/linalg/operators.py`
- Read: full (class body, including `_find_block`, `_map`, `_forward`, `_transpose`; the generated fused kernels `_fused_forward` and `_fused_scatter` were read only through their call sites)
1. Formulation: `(K x)_i = sum_l k_l x_(i + l - c)` with centre `c = len(kernel) // 2` (an index map of correlation type, not a flipped-kernel convolution); out-of-range indices follow `"zero"` (dropped), `"periodic"` (wrapped modulo n) or `"reflect"` (mirrored about the end points, `x_(-1) = x_0`, period 2n); the transpose scatter-adds through the same index map.
2. Time: construction is O(n k) (a Python loop over rows and kernel taps); `matvec` and `rmatvec` are O(n k), with a shared-stencil fast path for the contiguous interior rows when there are at least 8 of them and at most 24 taps.
3. Memory: the constructor stores the tap lists in several forms (`_taps`, `_flat`, per-row index and weight tuples), O(n k) tuples; no n x n matrix.
4. Stability: forward rows are summed with `math.fsum`; the transpose accumulates with plain additions in a fixed order; non-finite results are refused by `OperatorBase`; no error bound is stated.
5. Evidence: `tests/test_linalg_operators_krylov.py` (independent oracle: `materialize` compared with explicit entries for all three boundaries, adjoint check, row sum of one for a normalised periodic kernel, a hand-checked reflect case, a 4000-unknown `lsqr` deconvolution run); `tests/test_hot_path_equivalence_wave4.py` (bit-for-bit comparison with a frozen earlier implementation and golden digests); further use in `tests/test_benchmark_extended.py`, `tests/test_flexible_hybrid.py`, `tests/test_function_space_matrix_free.py`, `tests/test_gauss_newton_krylov.py`, `tests/test_krylov_results.py`, `tests/test_math_infra_contracts.py`, `tests/test_proximal_sparse.py`.
6. Fourier route: FFT convolution for a long kernel; for the `"periodic"` boundary the operator is circulant and is diagonalised by the DFT of the (index-shifted) kernel; `"zero"` is a linear (zero-padded) convolution; `"reflect"` corresponds to symmetric extension of the signal followed by a linear convolution.
7. Appropriate: conditional; the direct O(n k) form is appropriate for the short kernels used in the repository's benchmarks, and an FFT route pays only when the kernel length is comparable to n.
8. Difficulty: low for `"periodic"` and `"zero"`, medium for `"reflect"` (extension and boundary indexing must reproduce the existing index map exactly).
9. Consumers: `src/uncertis/inverse/benchmarks/catalog.py` (deconvolution benchmark), `src/uncertis/inverse/benchmarks/count_functional.py`; exported in `__all__` of `src/uncertis/numerics/linalg/__init__.py`.
10. Assumption changes: results would no longer be bit-identical to the pinned reference and digests; the transpose must stay the exact adjoint of the forward map for every boundary (including the correlation-type index map); for a kernel longer than the signal the periodic wrap folds taps.

### `uncertis.numerics.linalg.operators.FirstDifferenceOperator`
- Path: `src/uncertis/numerics/linalg/operators.py`
- Read: full
1. Formulation: `(D x)_i = (x_(i+1) - x_i) / h` with boundary `"none"` ((n-1) x n), `"periodic"` (n x n, `x_n = x_0`) or `"dirichlet"` ((n+1) x n, zero outside); the transpose is the negative backward difference with matching ends.
2. Time: O(n) per application.
3. Memory: O(n).
4. Stability: no compensated sums; the transpose is arranged to reproduce a previous accumulation order exactly.
5. Evidence: `tests/test_linalg_operators_krylov.py` (dense materialisation and adjoint checks), `tests/test_hot_path_equivalence_wave4.py` (bit-for-bit comparison with a frozen implementation).
6. Fourier route: for `"periodic"` the operator is circulant with eigenvalues `(exp(i 2 pi k / n) - 1) / h`; spectral differentiation would instead use `i 2 pi k / (n h)`, a different operator.
7. Appropriate: no; a two-point stencil costs O(n) and a transform would not reduce it. The periodic eigenvalue formula is useful only for analysis (for example a diagonal preconditioner of a regularised problem).
8. Difficulty: not applicable.
9. Consumers: `src/uncertis/inverse/identification/heat_flux.py`, `src/uncertis/inverse/linear/flexible_hybrid.py`, `src/uncertis/inverse/linear/proximal.py`, `src/uncertis/inverse/linear/sparse_penalties.py`; exported from `src/uncertis/numerics/linalg/__init__.py`.
10. Assumption changes: spectral differentiation would change the operator (non-local, exact for band-limited periodic signals, no longer a two-point difference).

### `uncertis.numerics.linalg.operators.GridGradientOperator`
- Path: `src/uncertis/numerics/linalg/operators.py`
- Read: full
1. Formulation: forward-difference gradient of an r x c row-major image, stacking horizontal and vertical differences, each set to zero on the last column or row (Neumann convention); the transpose is minus the discrete divergence.
2. Time: O(r c) per application.
3. Memory: O(r c).
4. Stability: no compensated sums; accumulation order fixed to match an earlier implementation.
5. Evidence: `tests/test_linalg_operators_krylov.py`, `tests/test_hot_path_equivalence_wave4.py`, `tests/test_proximal_sparse.py` (use in solver tests).
6. Fourier route: none; the boundary rule (zero difference on the last row and column) is not periodic, so the operator is not circulant, and two-point stencils need no transform.
7. Appropriate: no.
8. Difficulty: not applicable.
9. Consumers: `src/uncertis/inverse/linear/proximal.py`, `src/uncertis/inverse/linear/sparse_penalties.py`; exported from `src/uncertis/numerics/linalg/__init__.py`.
10. Assumption changes: a periodic gradient would be a different operator.

### `uncertis.numerics.linalg.operators.CallbackOperator`
- Path: `src/uncertis/numerics/linalg/operators.py`
- Read: partial (class signature and `_forward` / `_transpose` dispatch; the constructor validation was not re-read)
1. Formulation: wraps user-supplied `matvec` and `rmatvec` callables with a declared `shape`; the adjoint is not verified by the class.
2. Time: the cost of the callbacks plus O(n + m) validation.
3. Memory: the callbacks' own.
4. Stability: the output is validated for finiteness by `OperatorBase`; adjoint consistency is left to `adjoint_test`.
5. Evidence: used in 21 test files (for example `tests/test_assurance_cov_linalg_operators.py`, `tests/test_krylov_audit.py`, `tests/test_trace_logdet.py`); kind of evidence not individually inspected.
6. Fourier route: a lightweight host for an FFT-based `matvec` / `rmatvec` pair without a new class; `covariance_trace_estimate` already builds one from `apply` and `solve`.
7. Appropriate: yes as a prototyping attachment; a dedicated subclass is clearer if the operator is shipped.
8. Difficulty: low.
9. Consumers: `src/uncertis/measurement/inference/structured_covariance.py` (`covariance_trace_estimate`) and other solver front ends; exported from `src/uncertis/numerics/linalg/__init__.py`.
10. Assumption changes: the adjoint identity is the caller's responsibility.

### `uncertis.numerics.linalg.krylov.conjugate_gradient`
- Path: `src/uncertis/numerics/linalg/krylov.py`
- Read: partial (signature, docstring and the main iteration loop read; the final result assembly was not). This entry stands for the solver family that accepts any `LinearOperator`: `cgls`, `lsqr`, `lsmr` (in `krylov.py`), `minres` (`minres.py`), `minres_qlp` (`minres_qlp.py`), `gmres` (`gmres.py`), `lanczos_eigenpairs`, `hutchinson_trace`, `stochastic_lanczos_logdet` and `randomized_svd`; the bodies of all except `conjugate_gradient`, `hutchinson_trace` and `stochastic_lanczos_logdet` were not read.
1. Formulation: preconditioned conjugate gradient for `M x = b` with `M` symmetric positive definite, using only `matvec`; optional preconditioner `P ~ M^-1` applied through `P.matvec`, stopping on the recursive unpreconditioned residual `||r|| <= tol ||b||`, optional true-residual verification, breakdown reasons for non-positive curvature or a non-positive-definite preconditioner.
2. Time: one operator product and one preconditioner product per iteration plus O(n) vector work; the default iteration cap is 2n.
3. Memory: O(n) vectors, independent of the operator.
4. Stability: dot products use `math.fsum`; residual drift is addressed only with `verify_residual`; symmetry is assumed and not checked.
5. Evidence: `tests/test_krylov_audit.py`, `tests/test_preconditioned_solves.py`, `tests/test_trace_logdet.py` (exact `Fraction` elimination, closed-form spectra, bit-identity against a frozen earlier implementation `tests/krylov_cg_base_snapshot.py`, float literals recorded before the `verify_residual` option), and many more files (24 test files reference the name).
6. Fourier route: a fast `matvec` (FFT Toeplitz or circulant product) plugs in unchanged; a circulant preconditioner can be supplied through the `preconditioner` argument as an operator whose `matvec` solves a circulant system by FFT.
7. Appropriate: conditional; it pays when `matvec` is the dominant cost per iteration and the iteration count is moderate.
8. Difficulty: low for the plug-in, medium for a circulant preconditioner whose symmetric positive definiteness must be guaranteed.
9. Consumers: `src/uncertis/inverse/function_space/matrix_free.py`, `src/uncertis/inverse/gaussian/goal_oriented.py`, `src/uncertis/inverse/gaussian/laplace.py`, `src/uncertis/inverse/gaussian/qoi_covariance.py`, `src/uncertis/measurement/design/information/fisher_trace.py`, `src/uncertis/measurement/design/optimal/linear_robust.py`, `src/uncertis/numerics/linalg/covariance_preconditioner.py`, `src/uncertis/numerics/linalg/incomplete_factorization.py`; exported in `__all__` of `src/uncertis/numerics/linalg/__init__.py`.
10. Assumption changes: an FFT matvec has rounding different from the direct one, so iteration histories and the pinned bit-identity tests would not carry over; the preconditioner must be symmetric positive definite or the run stops with `"preconditioner_breakdown"`.

### `uncertis.numerics.linalg.krylov.hutchinson_trace`
- Path: `src/uncertis/numerics/linalg/krylov.py`
- Read: full
1. Formulation: `tr(M) ~ (1/s) sum_k z_k' M z_k` with Rademacher probes drawn from the stream children `("hutchinson", k)`, with the sample standard error; the variance formula for symmetric `M` is stated in the docstring.
2. Time: `probes` matrix-vector products plus O(n probes) probe generation and dot products.
3. Memory: O(n + probes).
4. Stability: `math.fsum` over probe values; no check of symmetry.
5. Evidence: `tests/test_trace_logdet.py`, `tests/test_krylov_audit.py` (enumeration of all sign vectors, closed forms, `Fraction` references), `tests/test_deflated_trace.py`, `tests/test_assurance_cov_linalg_krylov.py`.
6. Fourier route: a fast `matvec` (for example an FFT Toeplitz product) reduces each probe's cost; none inside the function.
7. Appropriate: conditional, through the operator only.
8. Difficulty: low.
9. Consumers: `src/uncertis/inverse/function_space/matrix_free.py`, `src/uncertis/measurement/design/optimal/linear_robust.py`, `covariance_trace_estimate` in `src/uncertis/measurement/inference/structured_covariance.py`; exported in `__all__` of `src/uncertis/numerics/linalg/__init__.py`.
10. Assumption changes: seeded estimates would shift by transform rounding.

### `uncertis.numerics.linalg.stochastic_quadrature.stochastic_lanczos_logdet`
- Path: `src/uncertis/numerics/linalg/stochastic_quadrature.py`
- Read: full (body from operator wrapping to the result assembly; the Lanczos recurrence `_lanczos_recurrence` in `krylov.py` was not read)
1. Formulation: stochastic Lanczos quadrature estimate of `log det M` for symmetric positive definite `M`: Rademacher start vectors, `m` Lanczos steps per probe, Gauss quadrature of `log` on the tridiagonal matrix, `n * sum_k w_k log(theta_k)` averaged over probes, with a truncation indicator from half the steps.
2. Time: `probes * steps` operator products; with reorthogonalisation O(probes steps^2 n) vector work.
3. Memory: O(steps n) for the basis when reorthogonalising, otherwise O(n).
4. Stability: positive definiteness refused through the smallest Ritz value (`<= 0` or below `n eps max(nodes)`); non-finite Lanczos coefficients refused; a breakdown tolerance controls early termination.
5. Evidence: `tests/test_trace_logdet.py` (closed-form Laplacian eigenvalues and determinant, cosine eigenvectors for the per-probe quadratic form, diagonal and low-rank operators, seeded coverage check, stored benchmark digest).
6. Fourier route: only through a fast `matvec` of a Toeplitz or circulant operator.
7. Appropriate: conditional; the result is stochastic and approximate, so it does not replace the Levinson `log_det` of `SymmetricToeplitz`.
8. Difficulty: low.
9. Consumers: none found by a search inside `src/uncertis` apart from the export in `__all__` of `src/uncertis/numerics/linalg/__init__.py`.
10. Assumption changes: none inside the function; the operator must remain symmetric positive definite to the stated threshold.

## Gaussian processes, Karhunen-Loeve expansions and random fields

### `uncertis.stats.processes.random_fields.covariance_matrix`
- Path: `src/uncertis/stats/processes/random_fields.py`
- Read: full
1. Formulation: dense symmetric matrix `C_ij = C(x_i, x_j)` for a `CovarianceKernel` (families `squared_exponential`, `exponential`, `matern32`, `matern52`, each a function of the point distance only) on scalar or coordinate-tuple points, with `kernel.variance` on the diagonal.
2. Time: O(n^2) kernel evaluations.
3. Memory: dense n x n.
4. Stability: no jitter or regularisation; positive semidefiniteness is not tested here.
5. Evidence: `tests/test_stochastic_processes.py` (kernel and KL tests; kind of evidence for the matrix itself not isolated), `tests/test_laplace_posterior.py` and other files use a different function of the same name.
6. Fourier route: for a stationary kernel on a regular one-dimensional grid the matrix is symmetric Toeplitz and is determined by its first column (O(n) kernel evaluations); on a regular multi-dimensional grid it is block Toeplitz with Toeplitz blocks.
7. Appropriate: conditional; the dense matrix is needed by `karhunen_loeve` (explicit eigendecomposition), so a Toeplitz representation helps only for products, sampling or solves, not for that eigendecomposition.
8. Difficulty: low for the first-column extraction on a regular grid.
9. Consumers: `karhunen_loeve` in the same module; exported by `src/uncertis/stats/processes/__init__.py`.
10. Assumption changes: a Toeplitz or circulant representation requires a regular grid and a stationary kernel; points that are irregular or weighted (Nystrom weights) break it.

### `uncertis.stats.processes.random_fields.karhunen_loeve`
- Path: `src/uncertis/stats/processes/random_fields.py`
- Read: full
1. Formulation: Nystrom discretisation of the covariance integral operator, `W^(1/2) C W^(1/2) psi = lambda psi` with `phi = W^(-1/2) psi`, computed by the library's symmetric (Jacobi) eigensolver; the leading modes whose eigenvalues reach `variance_fraction` of the discrete total variance (capped by `max_terms`) are kept, with signs normalised so that the largest-magnitude entry is positive.
2. Time: O(n^2) for the matrix plus the cost of the Jacobi eigendecomposition, stated in the module docstring as growing like n^3 and practical up to roughly 150 nodes.
3. Memory: dense n x n matrix and n x n eigenvector matrix.
4. Stability: a materially negative eigenvalue (below `-1e-8` times the largest magnitude) is refused; tiny negative eigenvalues are clipped to zero; the retained-mode rule uses `1 - 1e-12` of the threshold.
5. Evidence: `tests/test_stochastic_processes.py` (published reference: discrete KL on `[-1, 1]` against Ghanem-Spanos eigenpairs; analytic modes of the exponential kernel; sample covariance against theory; weight handling).
6. Fourier route: on a periodic regular grid with a stationary kernel the covariance is circulant and its eigenvectors are the discrete Fourier modes, so the eigenpairs follow from one FFT of the first column; a non-periodic Toeplitz covariance is not diagonalised by the DFT.
7. Appropriate: conditional; only for a periodic grid, and then it replaces the exact eigendecomposition of the given (possibly non-periodic) kernel by that of the periodised kernel.
8. Difficulty: medium (periodisation or circulant embedding of the kernel, and mode ordering and sign conventions must match the existing output).
9. Consumers: `karhunen_loeve_interval` in the same module, `src/uncertis/uq/modeling/random_field.py` through `KarhunenLoeveExpansion`; exported by `src/uncertis/stats/processes/__init__.py`.
10. Assumption changes: periodic boundary treatment, equal quadrature weights, stationarity and a regular grid; eigenvalues and modes would differ from the free-boundary ones near the ends of the interval.

### `uncertis.stats.processes.random_fields.KarhunenLoeveExpansion`
- Path: `src/uncertis/stats/processes/random_fields.py`
- Read: partial (`realize`, `sample` read in full; `eigenfunction_at`, `realize_at`, `pointwise_variance`, `covariance` not re-read)
1. Formulation: truncated expansion `H(x_i) = m + sum_k sqrt(lambda_k) xi_k phi_k(x_i)` evaluated at the nodes for given coefficients (`realize`), or for `size` independent standard-normal coefficient vectors (`sample`).
2. Time: `realize` is O(n M) with a `math.fsum` per node; `sample` is O(size n M).
3. Memory: stores the M eigenvectors of length n, O(n M).
4. Stability: sums use `math.fsum`; eigenvalues are stored non-negative.
5. Evidence: `tests/test_stochastic_processes.py` (field as named inputs, sample covariance against theory); the class name itself does not occur in any test file.
6. Fourier route: for a periodic stationary field the synthesis `sum_k xi_k sqrt(lambda_k) phi_k(x_i)` with Fourier modes is an inverse FFT; circulant-embedding sampling of a stationary field on a regular grid gives draws without computing the eigendecomposition.
7. Appropriate: conditional; the mode set is dense and arbitrary in the general case, so a transform applies only when the modes are Fourier modes.
8. Difficulty: medium.
9. Consumers: `src/uncertis/uq/modeling/random_field.py` (`RandomFieldInput.field`, `field_at`); exported by `src/uncertis/stats/processes/__init__.py`.
10. Assumption changes: the result is the same field law only for a stationary kernel on a regular grid with an embedding that is positive semidefinite; truncation to M modes would be replaced by the full-grid draw (the truncation error disappears but the variance-fraction control is lost).

### `uncertis.stats.processes.random_fields.exponential_kernel_kl_modes`
- Path: `src/uncertis/stats/processes/random_fields.py`
- Read: full
1. Formulation: exact leading eigenpairs of the exponential kernel `sigma^2 exp(-|x - y| / b)` on `[-a, a]`: even modes solve `c cos(omega a) - omega sin(omega a) = 0` and odd modes solve `omega cos(omega a) + c sin(omega a) = 0` with `c = 1/b`, found by Brent's method inside bracketing intervals; eigenvalue `2 c sigma^2 / (omega^2 + c^2)`.
2. Time: O(count) root solves.
3. Memory: O(count).
4. Stability: roots are bracketed in tangent-free forms and found to tolerance `1e-14`; `count` is capped at 500.
5. Evidence: `tests/test_stochastic_processes.py` (3 references; the discrete KL is compared with the analytic modes).
6. Fourier route: none; the eigenfunctions are sines and cosines at the transcendental frequencies `omega`, not at the harmonic grid frequencies of a DFT.
7. Appropriate: no.
8. Difficulty: not applicable.
9. Consumers: none found by a search inside `src/uncertis` apart from the export in `src/uncertis/stats/processes/__init__.py`.
10. Assumption changes: none.

### `uncertis.inverse.function_space.representation.SpectralGaussianPrior`
- Path: `src/uncertis/inverse/function_space/representation.py`
- Read: partial (class docstring, `eigenvalue`, `coefficient_covariance`, `trace` and `sample` read; the dataclass validation body and `SineBasis._matrix` were read only at the call site)
1. Formulation: Gaussian prior on `[0, L]` with covariance `a^2 (kappa^2 - Laplacian)^-s` (Dirichlet conditions), whose eigenfunctions are sines and whose eigenvalues are `a^2 (kappa^2 + (k pi / L)^2)^-s`; `sample` draws independent coefficients with these variances and synthesises the field as a sine sum at the requested points.
2. Time: `sample` costs O(points modes) per draw for the direct synthesis, with a `math.fsum` per point, plus O(points modes) once to build the sine matrix.
3. Memory: dense points x modes basis matrix, O(points modes).
4. Stability: trace-class condition `s > 1/2` enforced by validation; sums use `math.fsum`.
5. Evidence: `tests/test_function_space.py` (12 references; covariance and sampling tests, including refusals for smoothness at or below 1/2).
6. Fourier route: fast discrete sine transform (DST) for the synthesis on a uniform grid of points `x_i = i L / (N + 1)` (sine functions at harmonic frequencies), replacing the direct sine sum.
7. Appropriate: conditional; the points are arbitrary in the current interface, so the transform applies only if the caller's points are the regular DST nodes.
8. Difficulty: medium (a DST needs a regular interior grid, mode counts matched to the grid, and a normalisation matched to `SineBasis`).
9. Consumers: no caller inside `src/uncertis` found by a search besides the exports in `__all__` of `representation.py` and `src/uncertis/inverse/__init__.py`.
10. Assumption changes: regular grid required; the DST path evaluates only at the grid nodes and no longer at arbitrary points; results would differ from the direct sum by transform rounding.

### `uncertis.inverse.function_space.subspaces.WhittleMaternPrior1D`
- Path: `src/uncertis/inverse/function_space/subspaces.py`
- Read: partial (class docstring and constructor read; `_band_cholesky` read through its documented loops; `sample`, `solve_precision` and the matrix-free factor operator were not re-read)
1. Formulation: discrete Whittle-Matern prior with precision `Q = h L_h^alpha / a^2`, `L_h = kappa^2 I - D2` (second difference over `h^2`), `alpha` 1 or 2, Dirichlet (`h = L/(n+1)`) or Neumann (cell centres, mirror ghost cell, `h = L/n`) boundaries; `Q` is banded with half bandwidth `alpha` and factored by a banded Cholesky; draws are `L^-T xi`.
2. Time: factorisation O(n alpha^2); each draw and each precision solve O(n alpha).
3. Memory: O(n alpha); `dense_precision` builds the dense matrix on request for small n.
4. Stability: non-positive or non-finite pivots in the banded Cholesky raise `ValueError`; no pivoting.
5. Evidence: `tests/test_function_space_extended.py` (21 references to the class; covariance against the Matern covariance, boundary-effect checks; kind of oracle not individually inspected).
6. Fourier route: the constant-coefficient operator `kappa^2 I - D2` with these two boundary rules is diagonalised by a discrete sine transform (Dirichlet) or a discrete cosine transform (Neumann, cell-centred), which would give covariance products and draws by transform; the banded solve is already O(n).
7. Appropriate: no; the banded route is O(n), exact and already available.
8. Difficulty: not applicable.
9. Consumers: no caller found by a search inside `src/uncertis` besides the exports in `__all__` of `subspaces.py` and `src/uncertis/inverse/__init__.py`.
10. Assumption changes: a transform route would be for covariance products (`Q^-1 v`), which the banded factor already provides in O(n).

### `uncertis.inverse.function_space.subspaces.cosine_spectral_prior`
- Path: `src/uncertis/inverse/function_space/subspaces.py`
- Read: full
1. Formulation: diagonal coefficient covariance `a^2 (kappa^2 + (k pi / L)^2)^-s`, `k = 0..n-1`, for the Neumann cosine basis (`CosineBasis`).
2. Time: O(n).
3. Memory: O(n).
4. Stability: parameter validation only.
5. Evidence: `tests/test_function_space_extended.py` (3 references).
6. Fourier route: the associated field synthesis is a discrete cosine transform of the coefficients on a regular grid; the function itself returns only the diagonal covariance and needs no transform.
7. Appropriate: no for this function.
8. Difficulty: not applicable.
9. Consumers: no caller inside `src/uncertis` found by a search apart from the exports in `__all__` of `subspaces.py` and `src/uncertis/inverse/__init__.py`.
10. Assumption changes: none.

### `uncertis.uq.surrogates.gaussian_process.gaussian_process_log_marginal_likelihood`
- Path: `src/uncertis/uq/surrogates/gaussian_process.py`
- Read: partial (signature, docstring, the pure-Python branch up to the first gradient loop; `_assemble`, the dense-backend branch and the remaining gradient accumulation were not read)
1. Formulation: `-1/2 y' K^-1 y - 1/2 log det K - n/2 log 2 pi` with `K` the dense ARD kernel matrix (`squared_exponential`, `matern52`, `matern32`) plus an explicit diagonal term, and its exact gradient from `1/2 tr((alpha alpha' - K^-1) dK/d theta)`.
2. Time: O(n^3) for the Cholesky factorisation and the triangular inversion, plus O(n^2 d) for the kernel matrix and the gradient contraction.
3. Memory: dense n x n matrices (kernel, factor, inverse-factor columns, per-parameter pieces).
4. Stability: no silent jitter (a non-positive-definite matrix raises `ValueError` suggesting a larger nugget); explicit nugget, optional relative nugget and optional noise variance; condition numbers are reported by the fitting layer; dense backends may replace the Cholesky.
5. Evidence: `tests/test_surrogate_numerics.py` (independent oracle: dense reference likelihood with an explicit `inverse_spd`), `tests/test_hot_path_equivalence.py` and `tests/test_hot_path_equivalence_wave6.py` (bit-for-bit comparison with frozen implementations and golden digests), `tests/test_linalg_backend.py` (backend comparison).
6. Fourier route: for stationary kernels on a regular one-dimensional grid `K` is Toeplitz and could use FFT products and a circulant preconditioner in a conjugate-gradient solve with stochastic log-determinant and trace estimates.
7. Appropriate: no for the general interface (scattered, multi-dimensional training inputs, exact gradient needs `K^-1` entries, exactness and bit-identity are pinned by tests); conditional only for a separate gridded-input variant.
8. Difficulty: high.
9. Consumers: `fit_gaussian_process` and the hyperparameter machinery of `gaussian_process.py`; `src/uncertis/uq/surrogates/gp_bayes.py` and `pc_kriging.py` (by name, not re-read); exported through `src/uncertis/uq/surrogates/__init__.py` (not re-checked).
10. Assumption changes: a stochastic or iterative variant gives an estimate with noise rather than the exact likelihood and gradient, and the exact-gradient optimisation would change; regular grid and a stationary kernel required.

### `uncertis.uq.surrogates.gaussian_process.GaussianProcessRegression`
- Path: `src/uncertis/uq/surrogates/gaussian_process.py`
- Read: partial (class header and `fit_gaussian_process` signature region; `__post_init__`, `predict_with_variance`, `leave_one_out` not read line by line)
1. Formulation: fitted GP surrogate holding the dense Cholesky factor of the standardised training kernel matrix; `predict_with_variance` solves a triangular system against the cross-covariance per query point; `leave_one_out` uses the diagonal of `K^-1`.
2. Time: O(n^3) at fit; O(n^2) per prediction point after factorisation.
3. Memory: O(n^2) for the factor (and for `K^-1` when requested).
4. Stability: refusal of a non-positive-definite matrix; conditioning warning types and a condition number are part of the fitted object.
5. Evidence: `tests/test_hot_path_equivalence_wave6.py` (bit-for-bit comparison and golden digests), `tests/test_ak_subset.py` (use as a component).
6. Fourier route: for a regular-grid stationary case, FFT Toeplitz products and conjugate-gradient solves could replace the dense factor in prediction.
7. Appropriate: no for the existing scattered, possibly multi-dimensional interface; the exact factor is the pinned behaviour.
8. Difficulty: high.
9. Consumers: `src/uncertis/engineering/reliability/active_learning.py`, `ak_subset.py`, `population_posterior.py`, `src/uncertis/inverse/nonlinear/multifidelity.py`; exported in `src/uncertis/uq/surrogates/__init__.py` (not re-checked).
10. Assumption changes: as for the likelihood.

### `uncertis.uq.surrogates.gp_advanced.fit_kernel_gp`
- Path: `src/uncertis/uq/surrogates/gp_advanced.py`
- Read: partial (module docstring, `KernelGaussianProcess` field list and a search of definitions; `fit_kernel_gp` and the kernel classes (`StationaryKernel`, `PeriodicKernel`, `RationalQuadraticKernel`, `LinearKernel`, `WhiteKernel`, `SumKernel`, `ProductKernel`) were not read in full)
1. Formulation: GP with a composite kernel (stationary ARD, periodic, rational-quadratic, linear, white, sums and products) fitted by type-II maximum likelihood with exact log-hyperparameter gradients, BFGS inside the box `|theta| <= 15`, and a dense Cholesky factorisation per evaluation.
2. Time: O(n^3) per likelihood evaluation plus O(n^2 d) kernel assembly and gradient work (from the module description and the imported `_fast_cholesky`; the loop bodies were not read).
3. Memory: dense n x n.
4. Stability: explicit nugget policy (no silent jitter); 1-norm condition number of the factorised matrix is reported in every fit (module docstring).
5. Evidence: `tests/test_gp_advanced.py` and `tests/test_assurance_cov_uq_surrogates_gp_advanced.py` (kind of evidence not inspected).
6. Fourier route: stationary kernels on a regular one-dimensional grid are Toeplitz (the periodic kernel on a grid with matching period is circulant); none for sums that include non-stationary components or for scattered inputs.
7. Appropriate: no for the general interface; conditional for a gridded-input variant.
8. Difficulty: high.
9. Consumers: `src/uncertis/inverse/nonlinear/multifidelity.py` (not re-checked) and tests; exports in `src/uncertis/uq/surrogates/__init__.py` (not re-checked).
10. Assumption changes: as for `gaussian_process_log_marginal_likelihood`.

### `uncertis.measurement.inference.nonstationary_correlation.gaussian_field_posterior`
- Path: `src/uncertis/measurement/inference/nonstationary_correlation.py`
- Read: full (function body); the Gibbs and warped covariance builders in the same module were not read
1. Formulation: conditional (posterior) mean and covariance of a Gaussian field on a dense covariance matrix (stationary or non-stationary Gibbs or warped kernels) given noisy observations at selected indices, through a Cholesky factor of the observed block.
2. Time: O(n_obs^3) for the Cholesky of the observed block and O(N^2 n_obs) for the posterior covariance (N field points, `n_obs` observations; the code solves one triangular pair per field point), plus the cost of building the dense covariance.
3. Memory: dense N x N covariance and posterior covariance.
4. Stability: Cholesky of the observed block with refusals for malformed input; no jitter.
5. Evidence: `tests/test_measurement_cubature7_nonstationary.py` (15 references to the function; the docstring states checks against the information form and sequential scalar updates, which were not inspected in the test file).
6. Fourier route: none for the Gibbs and warped kernels, which are not stationary; the stationary `squared_exponential_correlation` builder in the same module would be Toeplitz on a regular grid.
7. Appropriate: no.
8. Difficulty: not applicable.
9. Consumers: no caller inside `src/uncertis` found by a search apart from package exports.
10. Assumption changes: not applicable.

### `uncertis.engineering.aerospace.wind_loads.SyntheticWindField`
- Path: `src/uncertis/engineering/aerospace/wind_loads.py`
- Read: partial (class docstring, validation, spectral weights, `perturbation`; `speed`, `profile`, `taper`, `mean` not read)
1. Formulation: wind profile `w(h) = a T(h) [jet(h) + sigma sum_k sqrt(lam_k) xi_k phi_k(h)]` with a cosine basis on `[0, H]` and squared-exponential spectral weights `exp(-(k pi ell / H)^2 / 2)`; `perturbation` evaluates the cosine sum at one altitude.
2. Time: O(K) per altitude, with K defaulting to 8.
3. Memory: O(K).
4. Stability: the truncation must retain at least 95 percent of the spectral weight (checked against a 2000-term reference sum) or construction raises.
5. Evidence: `tests/test_aerospace_wind_loads.py` (closed-form basis function, variance against the expansion, validation refusals, no-wind reductions).
6. Fourier route: a discrete cosine transform would evaluate the same sum on a regular altitude grid; none is useful at K = 8 evaluated at a few altitudes.
7. Appropriate: no.
8. Difficulty: not applicable.
9. Consumers: `wind_load_history` and `wind_loads_model` in the same module; exported in `__all__` of the module.
10. Assumption changes: none.

## Fourier amplitude sensitivity test

### `uncertis.uq.sensitivity.fast.fast_indices`
- Path: `src/uncertis/uq/sensitivity/fast.py`
- Read: full (together with the private helpers `_triangle`, `_tables`, `_power`, `_extended_fast` and `_fast_result` that carry the computation; the module docstring header was not read)
1. Formulation: extended FAST for a plain function of independent inputs mapped through marginal quantile functions; for each input i and each of R random-phase resamples, a search curve of N odd points `s_j = 2 pi (j - h)/N` is built with input i at the high frequency `omega = (N-1) // (2M)` and the others at the complementary frequencies, through `u = 1/2 + arcsin(sin(w s + p))/pi`; the first-order index is `sum_{p=1..M} P(p omega) / V` and the total effect is `1 - sum_{k=1..omega//2} P(k) / V`, with `P(k) = 2|c_k|^2` and `c_k = (1/N) sum_j y_j exp(-i k s_j)` of the centred output and `V` the mean square of the centred output.
2. Time: model evaluations dominate with `d R N` calls; the spectral step costs O(N (M + omega//2)) per curve through `_power` (a direct trigonometric sum per harmonic, O(N) each), that is roughly O(N^2 / (4M)) per curve, for `d R` curves.
3. Memory: O(N + d) per curve (output list, two cosine and sine tables of length N); no dense matrices.
4. Stability: sums use `math.fsum`; the unit-cube map is clipped to `[2^-52, 1 - 2^-52]`; a constant output along a curve raises `ValueError`; non-finite model output is rejected; the sample-size rule `N >= 4 M^2 max(2d - 3, 1) + 1` and odd N are enforced.
5. Evidence: `tests/test_tornado_and_fast.py` (closed forms for additive linear and product models, published Ishigami indices, agreement with `sobol_analysis` within combined errors, a reference implementation of the frequency rule, same-seed reproducibility, argument validation, and a measured bias test for adjacent low frequencies).
6. Fourier route: FFT harmonic analysis of each curve, one transform of the centred output giving every `|c_k|^2` at once (the grid offset rotates only the phase of `c_k`, so the power is unchanged).
7. Appropriate: conditional; the transform has to be of odd length N, so a radix-2 transform does not apply and an arbitrary-length algorithm is needed; it pays when the spectral step, not the model evaluation, dominates.
8. Difficulty: low for the mathematics (replace `_power` calls by bins of one transform), medium for odd, arbitrary-length N.
9. Consumers: `fast_analysis` (same module) calls the same private core; exported in `__all__` of `src/uncertis/uq/sensitivity/__init__.py`; no other caller inside `src/uncertis`.
10. Assumption changes: rounding differs from the direct `fsum` sums (indices not bit-identical); the harmonic set is unchanged; the truncation error of the spectrum, set by M, is unaffected.

### `uncertis.uq.sensitivity.fast.fast_analysis`
- Path: `src/uncertis/uq/sensitivity/fast.py`
- Read: full
1. Formulation: the same extended FAST estimator for a `ProbabilisticModel` with independent inputs (refused if the copula is non-identity), evaluated through the model's unit-cube function; the reported evaluation count is the difference of the model's counter.
2. Time: as for `fast_indices`: `d R N` model runs plus the O(N (M + omega//2)) spectral step per curve.
3. Memory: as for `fast_indices`.
4. Stability: as for `fast_indices`; dependent inputs are refused.
5. Evidence: `tests/test_tornado_and_fast.py` (Ishigami through `ishigami_model`, agreement with the Sobol estimator, argument validation).
6. Fourier route: as for `fast_indices` (shared private core).
7. Appropriate: conditional, as for `fast_indices`.
8. Difficulty: low once the shared core is changed.
9. Consumers: none found by a search inside `src/uncertis` apart from `src/uncertis/uq/sensitivity/__init__.py` (exported in `__all__`).
10. Assumption changes: as for `fast_indices`.

### `uncertis.uq.sensitivity.fast.rbd_fast_indices`
- Path: `src/uncertis/uq/sensitivity/fast.py`
- Read: full (with `_rbd`, `_rbd_result`)
1. Formulation: random balance design on a plain function: one triangle curve of N odd points is permuted independently for each input, the function is evaluated at the N permuted points, and for each input the output is re-sorted into the order of that input and its first M harmonic powers are summed and divided by the variance; the Tissot-Prieur correction `(S - lam)/(1 - lam)` with `lam = 2M/N` is applied by default; R replicates give the spread.
2. Time: `R N` function calls and O(R d N) for permutation and regrouping; the spectral step costs O(M N) per input per replicate through `_power`.
3. Memory: O(d N) for the permutations and O(N) for the tables and the regrouped output.
4. Stability: N odd, `2M < N`, replicates at least 2; non-finite and constant output refused; `math.fsum` throughout.
5. Evidence: `tests/test_tornado_and_fast.py` (additive linear model, the predicted positive bias of the raw estimator, product model first-order index 3/7, Ishigami against published first-order values, plain-function entry, validation).
6. Fourier route: FFT of the regrouped signal per input per replicate, or only the first M bins.
7. Appropriate: no for typical settings; only M harmonics are needed (the direct sum is O(M N) per input), so a full transform brings a gain only when M is comparable to log N.
8. Difficulty: low.
9. Consumers: `rbd_fast_analysis` (same module); exported in `__all__` of `src/uncertis/uq/sensitivity/__init__.py`.
10. Assumption changes: as for `fast_indices` (rounding); the bias correction depends on M and N, not on the transform.

### `uncertis.uq.sensitivity.fast.rbd_fast_analysis`
- Path: `src/uncertis/uq/sensitivity/fast.py`
- Read: full
1. Formulation: random balance design for a `ProbabilisticModel` with independent inputs, using the model's unit-cube function.
2. Time: `R N` model runs plus the spectral step of `rbd_fast_indices`.
3. Memory: as for `rbd_fast_indices`.
4. Stability: as for `rbd_fast_indices`; dependent inputs refused.
5. Evidence: `tests/test_tornado_and_fast.py` (Ishigami with `harmonics=8`, `replicates=6`, tolerance five standard errors plus 0.03).
6. Fourier route: as for `rbd_fast_indices`.
7. Appropriate: no, as for `rbd_fast_indices`.
8. Difficulty: low.
9. Consumers: none found by a search inside `src/uncertis` besides the export in `src/uncertis/uq/sensitivity/__init__.py`.
10. Assumption changes: as for `rbd_fast_indices`.

### `uncertis.uq.sensitivity.fast.fast_frequencies`
- Path: `src/uncertis/uq/sensitivity/fast.py`
- Read: full
1. Formulation: returns `omega_max = (N-1) // (2M)` and, for `d >= 3`, the `d - 1` complementary integer frequencies `1 + (k (top - 1)) // (d - 2)` with `top = omega_max // (2M)`; `d = 2` gives `(1,)`, `d = 1` none; N must be odd and at least `fast_sample_size`.
2. Time: O(d).
3. Memory: O(d).
4. Stability: integer arithmetic; refusals for even N and for N below the sample-size rule.
5. Evidence: `tests/test_tornado_and_fast.py` (Nyquist and distinctness rules for the plan; equality with a published frequency rule written out in the test; rejection of rule violations).
6. Fourier route: none; this is frequency planning, not a transform.
7. Appropriate: no.
8. Difficulty: not applicable.
9. Consumers: `_extended_fast` and `_fast_result` in the same module; exported in `__all__` of `src/uncertis/uq/sensitivity/__init__.py`.
10. Assumption changes: none.

### `uncertis.uq.sensitivity.fast.fast_sample_size`
- Path: `src/uncertis/uq/sensitivity/fast.py`
- Read: full
1. Formulation: `4 M^2 max(2d - 3, 1) + 1`, the smallest odd curve length meeting the Nyquist rule `N >= 2 M omega_max + 1` with distinct complementary frequencies at least two apart.
2. Time: O(1).
3. Memory: O(1).
4. Stability: integer arithmetic; arguments validated as integers at least one.
5. Evidence: `tests/test_tornado_and_fast.py` (plan tests, documented values for `M = 4`).
6. Fourier route: none.
7. Appropriate: no.
8. Difficulty: not applicable.
9. Consumers: `fast_frequencies` (same module); exported in `__all__` of `src/uncertis/uq/sensitivity/__init__.py`.
10. Assumption changes: none.

### `uncertis.uq.sensitivity.fast.FastResult`
- Path: `src/uncertis/uq/sensitivity/fast.py`
- Read: full (field list, `as_mapping`, `ranking`)
1. Formulation: frozen record of first-order and total-effect indices, their phase-resampling standard errors, the per-resample estimates and the plan (N, M, `omega_max`, complementary frequencies, R, evaluation count, mean variance); `ranking` orders inputs by total effect.
2. Time: O(d log d) for `ranking`.
3. Memory: O(R d).
4. Stability: not applicable.
5. Evidence: `tests/test_tornado_and_fast.py` (returned by the FAST tests); the class name itself is not counted separately.
6. Fourier route: none.
7. Appropriate: no.
8. Difficulty: not applicable.
9. Consumers: returned by `fast_indices` and `fast_analysis`; exported in `__all__` of `src/uncertis/uq/sensitivity/__init__.py`.
10. Assumption changes: none.

### `uncertis.uq.sensitivity.fast.RBDFastResult`
- Path: `src/uncertis/uq/sensitivity/fast.py`
- Read: partial (the field list was inferred from the constructor calls in `_rbd_result` and the ranking method seen in the file; the class docstring was not read)
1. Formulation: frozen record of corrected first-order indices, their standard errors, raw (uncorrected) indices, per-replicate estimates, N, M, the bias-correction flag, the bias `2M/N`, the evaluation count and the mean variance.
2. Time: O(d log d) for `ranking`.
3. Memory: O(R d).
4. Stability: not applicable.
5. Evidence: `tests/test_tornado_and_fast.py` (returned by the RBD tests).
6. Fourier route: none.
7. Appropriate: no.
8. Difficulty: not applicable.
9. Consumers: returned by `rbd_fast_indices` and `rbd_fast_analysis`; exported in `__all__` of `src/uncertis/uq/sensitivity/__init__.py`.
10. Assumption changes: none.

## MCMC effective sample size and autocorrelation

### `uncertis.stats.inference.mcmc.core.effective_sample_size`
- Path: `src/uncertis/stats/inference/mcmc/core.py`
- Read: full (the public function and the private core `_ess`, with `_validated_chains` and `_split_chains` known from their documented behaviour and not re-read)
1. Formulation: multi-chain effective sample size by Geyer's initial positive and initial monotone sequences on the combined autocorrelation `rho_t = 1 - (W - mean_m c_{t,m}) / var+` (within-chain autocovariances `c_{t,m}` with divisor n, `W` the within-chain variance, `var+ = (n-1)/n W + B/n`), with `tau = -1 + 2 sum_{t<T} rho_t + rho_T` (the last term only when positive), `tau >= 1/log10(M n)`, and `ESS = M n / tau`; chains are split in half by default.
2. Time: each `rho(t)` costs O(M n) through a direct lag sum; the pair loop runs up to the stopping lag `T` (bounded by `n - 5`), so the cost is O(M n T) and O(M n^2) in the worst case.
3. Memory: O(M n) for the centred copy of the chains plus an O(n) list of autocorrelations.
4. Stability: lag sums use the built-in `sum` within a chain and `math.fsum` across chains; the divisor is n (biased autocovariance); `pooled <= 0` returns `nan`; the stopping rule follows the reference implementation named in the docstring; for `n <= 5` the result is `tau = 2`.
5. Evidence: `tests/test_assurance_cov_stats_mcmc_core.py` (hand-checked `tau = 2` case for four draws, undefined value for constant chains); `tests/test_mcmc_diagnostics_autodiff.py` (AR(1) chains against the closed-form `n (1 - phi) / (1 + phi)` within 15 percent, a drifting chain penalised by splitting); further uses in solver tests listed under the consumers.
6. Fourier route: FFT autocovariance of each centred chain (zero-padded to avoid circular wrap), giving all lags in O(M n log n); the stopping lag is then read from the same array.
7. Appropriate: conditional; the direct sum is cheaper when the stopping lag is short, which is the usual case for well-mixing chains; the transform is attractive for long, strongly autocorrelated chains.
8. Difficulty: low for the mathematics (linear, zero-padded autocovariance), medium for reproducing the existing values.
9. Consumers: `src/uncertis/inverse/nonlinear/multifidelity.py`, `src/uncertis/inverse/sampling/laplace.py`, `src/uncertis/inverse/sampling/local_approximation.py`, `src/uncertis/stats/inference/mcmc/delayed_acceptance.py`, `src/uncertis/stats/inference/mcmc/ensemble.py` (method of the ensemble result), `src/uncertis/stats/inference/mcmc/predictive_checks.py`, `src/uncertis/workflow/inverse_study.py`, and through the functions below; exported in `__all__` of `src/uncertis/stats/inference/__init__.py`.
10. Assumption changes: the autocovariance would be computed by a linear (zero-padded) transform with the same divisor n, so values agree only to rounding; circular (unpadded) autocorrelation would bias the high lags and change the estimate.

### `uncertis.stats.inference.mcmc.core.bulk_effective_sample_size`
- Path: `src/uncertis/stats/inference/mcmc/core.py`
- Read: full
1. Formulation: split chains are rank-normalised to normal scores (`Phi^-1((r - 3/8) / (S + 1/4))`) and passed to the same `_ess`; constant draws give `nan`.
2. Time: O(S log S) for the ranking plus the cost of `_ess`, O(M n T).
3. Memory: O(M n).
4. Stability: as for `effective_sample_size`; ranking removes the dependence on the scale of the draws.
5. Evidence: `tests/test_mcmc_diagnostics_autodiff.py` (AR(1) bulk ESS against the closed form; summary consistency).
6. Fourier route: as for `effective_sample_size`.
7. Appropriate: conditional, as for `effective_sample_size`.
8. Difficulty: low once `_ess` has a transform route.
9. Consumers: `src/uncertis/uq/validation/functional_calibration.py`, `src/uncertis/uq/validation/koh_emulator.py`; `summarize_draws` in the same module; exported in `__all__` of `src/uncertis/stats/inference/__init__.py`.
10. Assumption changes: as for `effective_sample_size`.

### `uncertis.stats.inference.mcmc.core.quantile_effective_sample_size`
- Path: `src/uncertis/stats/inference/mcmc/core.py`
- Read: full
1. Formulation: indicator chains `I(x <= q_p)` with `q_p` the type-7 sample quantile of all draws, split and passed to `_ess`; level 1 is replaced by `(S - 1/2)/S`; `nan` for a constant indicator.
2. Time: O(S log S) for the quantile plus O(M n T) for `_ess`.
3. Memory: O(M n).
4. Stability: as for `effective_sample_size`.
5. Evidence: `tests/test_mcmc_diagnostics_autodiff.py` (6 references).
6. Fourier route: as for `effective_sample_size`; indicator chains are binary, so the autocovariance transform is identical in form.
7. Appropriate: conditional.
8. Difficulty: low.
9. Consumers: `src/uncertis/measurement/inference/sbc_thinning.py` (`_min_quantile_ess` calls it once per quantile level, 19 levels by default), `tail_effective_sample_size` and `mcse_quantile` in the same module; exported in `__all__` of `src/uncertis/stats/inference/__init__.py`.
10. Assumption changes: as for `effective_sample_size`.

### `uncertis.stats.inference.mcmc.core.tail_effective_sample_size`
- Path: `src/uncertis/stats/inference/mcmc/core.py`
- Read: full
1. Formulation: the minimum of `quantile_effective_sample_size` at levels 0.05 and 0.95; `nan` if either is `nan`.
2. Time: two evaluations of the quantile ESS.
3. Memory: O(M n).
4. Stability: inherited.
5. Evidence: `tests/test_mcmc_diagnostics_autodiff.py` (5 references).
6. Fourier route: inherited.
7. Appropriate: conditional.
8. Difficulty: low.
9. Consumers: `summarize_draws` in the same module; exported in `__all__` of `src/uncertis/stats/inference/__init__.py`.
10. Assumption changes: inherited.

### `uncertis.stats.inference.mcmc.core.monte_carlo_standard_error`
- Path: `src/uncertis/stats/inference/mcmc/core.py`
- Read: full
1. Formulation: `sqrt(var / ESS)` with `var` the unbiased sample variance of the pooled draws and `ESS` from `effective_sample_size` (split chains).
2. Time: O(M n) plus the cost of the ESS.
3. Memory: O(M n).
4. Stability: `nan` when the ESS is undefined.
5. Evidence: `tests/test_assurance_cov_stats_mcmc_core.py` (constant chains give `nan`), `tests/test_measurement_calibration_nonlinear.py` and others (use as a component).
6. Fourier route: inherited.
7. Appropriate: conditional.
8. Difficulty: low.
9. Consumers: `src/uncertis/uq/monte_carlo/stein.py`; exported in `__all__` of `src/uncertis/stats/inference/__init__.py`.
10. Assumption changes: inherited.

### `uncertis.stats.inference.mcmc.core.mcse_quantile`
- Path: `src/uncertis/stats/inference/mcmc/core.py`
- Read: full
1. Formulation: Monte Carlo standard error of a posterior quantile from the quantile ESS `S_eff`: the half-width between the order statistics at the `Phi(-1)` and `Phi(+1)` quantiles of `Beta(S_eff p + 1, S_eff (1-p) + 1)`, mapped through the sorted draws.
2. Time: O(S log S) for the sort plus the quantile ESS.
3. Memory: O(S).
4. Stability: `nan` when the quantile ESS is undefined; index clamping at both ends.
5. Evidence: `tests/test_mcmc_diagnostics_autodiff.py` (6 references).
6. Fourier route: inherited through the quantile ESS only.
7. Appropriate: conditional.
8. Difficulty: low.
9. Consumers: `summarize_draws` in the same module; exported in `__all__` of `src/uncertis/stats/inference/__init__.py`.
10. Assumption changes: inherited.

### `uncertis.measurement.inference.initial_sequence.initial_sequence_estimates`
- Path: `src/uncertis/measurement/inference/initial_sequence.py`
- Read: partial (the function body and its docstring were read; the module docstring, `greatest_convex_minorant` and the thinning helpers `_min_indicator_ess`, `initial_sequence_thinning_rule` and `initial_sequence_thinned_sampler` were not read)
1. Formulation: single-chain estimates of the asymptotic variance from Geyer's pair sums `Gamma_k = gamma_{2k} + gamma_{2k+1}` of the empirical autocovariances (divisor n), kept while positive, with monotone (running minimum) and convex (greatest convex minorant) versions and three variance estimates `-gamma_0 + 2 sum Gamma`.
2. Time: O(n m) for the truncation index m (documented in the function docstring and visible in the lag-by-lag `fsum` loops).
3. Memory: O(n + m).
4. Stability: `math.fsum` in each autocovariance; a constant chain is refused; the positive-pair stopping rule is the only truncation.
5. Evidence: `tests/test_measurement_initial_sequence_cubature5.py` (closed form: the AR(1) asymptotic variance `1 / (1 - phi)^2` and its sum of exact autocovariances; independent computation of the pair sums and of the convex hull as a minimum over chords; seeded simulation).
6. Fourier route: FFT autocovariance of the centred chain (zero-padded), supplying all `gamma_k` at once.
7. Appropriate: conditional; the loop stops at the first non-positive pair, so the saving appears only for long truncation indices.
8. Difficulty: low.
9. Consumers: `initial_sequence_thinning_rule` and the thinned sampler in the same module (not read); exported in `__all__` of `src/uncertis/measurement/__init__.py`.
10. Assumption changes: rounding differs from the `fsum` autocovariances; positivity tests on pair sums near zero could flip the truncation index.

### `uncertis.measurement.calibration.calibration_structural.effective_sample_size`
- Path: `src/uncertis/measurement/calibration/calibration_structural.py`
- Read: full (function body)
1. Formulation: single-chain `ESS = N / (1 + 2 sum_k rho_k)` with autocorrelations summed in adjacent pairs while the pair sum is positive, without a monotone step; the result is clipped to `[1, N]`, and a constant chain returns 1.
2. Time: O(N L) with L the number of lags visited, hard-capped at 1000 lags (`max_lag = min(m - 2, 1000)`).
3. Memory: O(N).
4. Stability: `math.fsum` per lag; divisor `m` (biased); lag cap; at least four draws required.
5. Evidence: `tests/test_measurement_calibration_structural.py` (closed form: AR(1) ESS `N (1 - phi)/(1 + phi)` within 25 percent; independent draws near N; constant and short chains).
6. Fourier route: FFT autocorrelation of the chain, replacing both inner `fsum` sums for all lags at once.
7. Appropriate: no in practice; the 1000-lag cap bounds the direct cost, and a transform would not remove the cap.
8. Difficulty: low.
9. Consumers: `src/uncertis/measurement/calibration/calibration_eiv_variances.py` (imports it from `calibration_structural`) and a call in `calibration_structural.py`; exported in `__all__` of `calibration_structural.py` and `src/uncertis/measurement/__init__.py`.
10. Assumption changes: as for the other ESS routines; a different rounding could change where the pair sum becomes non-positive.

## Time-series models with autocovariance, periodogram or spectral density

No periodogram, spectral-density estimator or Whittle likelihood exists under `src/uncertis/stats/timeseries` (search for `whittle`, `periodogram`, `spectral`, `fft` in that directory returned no match); the entries below are the autocovariance-based routines of that package.

### `uncertis.stats.timeseries.descriptive.autocovariance`
- Path: `src/uncertis/stats/timeseries/descriptive.py`
- Read: full
1. Formulation: biased sample autocovariance `gamma_hat(h) = (1/n) sum_{t=1}^{n-h} (x_t - x_bar)(x_{t+h} - x_bar)` for `h = 0..max_lag` (default `min(n - 1, 10 log10 n)`); a constant series is refused.
2. Time: O(n L) with L the number of lags (one `math.fsum` of n - h products per lag).
3. Memory: O(n + L).
4. Stability: `math.fsum` per lag; divisor n keeps the autocovariance matrix positive semidefinite (module docstring).
5. Evidence: `tests/test_timeseries.py` (3 references), `tests/test_r_parity.py` (R reference values for `acf` and `pacf`, which call this function), `tests/test_timeseries_extensions.py`.
6. Fourier route: FFT autocovariance (zero-padded transform of the centred series, inverse transform of the squared modulus), giving all lags in O(n log n); the same array yields a periodogram.
7. Appropriate: conditional; with the default lag count `10 log10 n` the direct sum is already small, and the transform pays only for large `max_lag`.
8. Difficulty: low.
9. Consumers: `acf`, `pacf`, `yule_walker` (`src/uncertis/stats/timeseries/arma.py`) and other time-series routines; exported in `__all__` of `src/uncertis/stats/timeseries/__init__.py`.
10. Assumption changes: the transform must be zero-padded to at least `2n - 1` to avoid circular wrap; values would differ from the `fsum` result by transform rounding, which matters for R-parity tolerances.

### `uncertis.stats.timeseries.descriptive.acf`
- Path: `src/uncertis/stats/timeseries/descriptive.py`
- Read: full (the body is `autocovariance` divided by lag zero)
1. Formulation: sample autocorrelation `gamma_hat(h) / gamma_hat(0)`.
2. Time: that of `autocovariance`.
3. Memory: O(n + L).
4. Stability: inherited.
5. Evidence: `tests/test_timeseries.py`, `tests/test_timeseries_extensions.py`, `tests/test_r_parity.py` (reference values from R `acf`).
6. Fourier route: inherited from `autocovariance`.
7. Appropriate: conditional, as for `autocovariance`.
8. Difficulty: low.
9. Consumers: `pacf`, `ljung_box` in the same module; exported in `__all__` of `src/uncertis/stats/timeseries/__init__.py`.
10. Assumption changes: inherited.

### `uncertis.stats.timeseries.descriptive.durbin_levinson`
- Path: `src/uncertis/stats/timeseries/descriptive.py`
- Read: full
1. Formulation: Durbin-Levinson recursion on an autocorrelation sequence `rho(0..K)`, returning the partial autocorrelations, the Yule-Walker coefficients of every order `1..K` and the normalised prediction variances `v_k = v_{k-1}(1 - phi_kk^2)`.
2. Time: O(K^2).
3. Memory: O(K^2), since the coefficient vector of every order is stored.
4. Stability: refuses `rho(0) != 1` (to 1e-12), a prediction variance at or below `1e-14`, and `abs(reflection) >= 1`; inner sums use `math.fsum`.
5. Evidence: `tests/test_timeseries.py` (3 references; kind of evidence not inspected).
6. Fourier route: none; this is a Toeplitz (Yule-Walker) solve whose exact algorithm is the recursion itself.
7. Appropriate: no.
8. Difficulty: not applicable.
9. Consumers: `pacf` and `yule_walker` (`src/uncertis/stats/timeseries/arma.py`); exported in `__all__` of `src/uncertis/stats/timeseries/__init__.py`.
10. Assumption changes: none.

### `uncertis.stats.timeseries.descriptive.ljung_box`
- Path: `src/uncertis/stats/timeseries/descriptive.py`
- Read: full
1. Formulation: `Q = n (n + 2) sum_{k=1..h} rho_k^2 / (n - k)` from `acf`, with `h - fitted_parameters` degrees of freedom and a chi-square upper tail probability.
2. Time: O(n h) through `acf`.
3. Memory: O(n + h).
4. Stability: the `acf` divisor is n; degrees of freedom must be at least one.
5. Evidence: `tests/test_timeseries.py` (6 references; kind of evidence not inspected).
6. Fourier route: inherited from `autocovariance`.
7. Appropriate: no; the lag count is small.
8. Difficulty: low.
9. Consumers: exported in `__all__` of `src/uncertis/stats/timeseries/__init__.py`; callers inside `src/uncertis` not checked.
10. Assumption changes: inherited.

### `uncertis.stats.timeseries.arma.yule_walker`
- Path: `src/uncertis/stats/timeseries/arma.py`
- Read: full
1. Formulation: AR(p) coefficients from `Gamma_p phi = gamma_p` by Durbin-Levinson on the biased sample autocovariances; innovation variance `gamma(0) prod(1 - phi_kk^2)`; asymptotic standard errors from the diagonal of the explicitly inverted dense Toeplitz matrix `Gamma_p`.
2. Time: O(n p) for the autocovariances, O(p^2) for the recursion and O(p^3) for `inverse_spd` of the dense p x p Toeplitz matrix.
3. Memory: dense p x p.
4. Stability: biased autocovariances guarantee a stationary estimate; the dense inverse is not checked for conditioning.
5. Evidence: `tests/test_timeseries.py` and `tests/test_r_parity.py` (reference values from R, per its docstring).
6. Fourier route: none beyond the FFT autocovariance of `autocovariance`; the Toeplitz solve and inverse are of order p.
7. Appropriate: no.
8. Difficulty: not applicable.
9. Consumers: exported in `__all__` of `src/uncertis/stats/timeseries/__init__.py`; callers inside `src/uncertis` not checked.
10. Assumption changes: none.

### `uncertis.stats.timeseries.unit_root.newey_west_variance`
- Path: `src/uncertis/stats/timeseries/unit_root.py`
- Read: full
1. Formulation: Bartlett-kernel long-run variance `gamma_0 + 2 sum_{j=1..l} (1 - j/(l+1)) gamma_j`, which is the lag-window estimate of the spectral density at frequency zero (times `2 pi`), with `gamma_j = (1/T) sum_{t>j} e_t e_{t-j}`.
2. Time: O(T l).
3. Memory: O(T).
4. Stability: non-negative by construction for the Bartlett weights; `math.fsum` per lag.
5. Evidence: `tests/test_timeseries_extensions.py` (4 references; kind of evidence not inspected).
6. Fourier route: FFT autocovariance of the residuals, or the periodogram smoothed by the Bartlett window evaluated at frequency zero.
7. Appropriate: no for the usual truncation lags (small relative to T).
8. Difficulty: low.
9. Consumers: `kpss_test` (`src/uncertis/stats/timeseries/unit_root.py`) and the change-point routine in `src/uncertis/stats/timeseries/changepoint.py`; exported in `__all__` of `src/uncertis/stats/timeseries/__init__.py`.
10. Assumption changes: a periodogram-based version would differ from the lag-sum form by the window's treatment of the end terms unless the transform is zero-padded and the Bartlett window is applied in the lag domain.

### `uncertis.stats.timeseries.arma.arma_autocovariance`
- Path: `src/uncertis/stats/timeseries/arma.py`
- Read: partial (function body and the docstrings of `_stationary_covariance` and the likelihood; `arma_state_space` and `_harvey_matrices` were not read)
1. Formulation: theoretical ARMA autocovariances `gamma(k) = Z T^k P Z'` from the Harvey state-space form, with the stationary state covariance `P` solving `P = T P T' + R R'` by pivoted Gaussian elimination on the `r (r + 1) / 2` distinct entries, then repeated products by the transition matrix.
2. Time: dominated by the dense solve of order `r (r + 1) / 2` for the state dimension `r`, plus O(K r^2) for the lag recursion.
3. Memory: dense `r (r + 1)/2` square system.
4. Stability: pivoted elimination (`lu_solve`); singular systems from unit-circle roots refused with `ValueError`.
5. Evidence: `tests/test_timeseries.py` (4 references) and `tests/test_spectral_adaptive.py` (3 references); kind of evidence not inspected.
6. Fourier route: sampled-spectrum inversion (IFFT of `sigma^2 |C|^2 / |D|^2` on a grid) gives the periodised autocovariance; the exact route is the state-space recursion.
7. Appropriate: no; the exact algorithm is available and the grid route is approximate.
8. Difficulty: low.
9. Consumers: exported in `__all__` of `src/uncertis/stats/timeseries/__init__.py`; callers inside `src/uncertis` not checked.
10. Assumption changes: periodisation error (aliasing) near the grid length for slowly decaying autocovariances.

### `uncertis.stats.timeseries.arma.arma_log_likelihood`
- Path: `src/uncertis/stats/timeseries/arma.py`
- Read: partial (function and docstring read; `_scalar_filter` and `_full_log_likelihood` not read)
1. Formulation: exact Gaussian log-likelihood of a stationary ARMA(p, q) by the prediction-error decomposition from a Kalman filter started at the stationary distribution.
2. Time: O(n r^2) in the time-domain filter for state dimension r (stated structure; the filter loops were not read).
3. Memory: O(r^2).
4. Stability: stationarity of the AR part and positive variance checked; non-invertible MA coefficients allowed.
5. Evidence: `tests/test_timeseries.py` (5 references; kind of evidence not inspected).
6. Fourier route: Whittle approximate likelihood from the periodogram `I(omega_k)` (FFT of the series) and the model spectrum on Fourier frequencies.
7. Appropriate: no for replacing the exact likelihood; a Whittle likelihood would be a separate approximate estimator.
8. Difficulty: medium (a new estimator with its own bias statement), not a drop-in change.
9. Consumers: exported in `__all__` of `src/uncertis/stats/timeseries/__init__.py`; callers inside `src/uncertis` not checked.
10. Assumption changes: stationarity, a long record and the loss of exact finite-sample structure; the value changes from exact to approximate.

## Characteristic functions, inversion and convolution of independent sums

A search for `gil_pelaez`, `davies` and numerical inversion of a characteristic function found none under `src/uncertis`; a search for `convolve` and `convolution` found no numerical convolution of continuous densities outside the entries below and the two measurement packages excluded from this part.

### `uncertis.stats.probability.random_variables.FiniteRandomVariable.characteristic_function`
- Path: `src/uncertis/stats/probability/random_variables.py`
- Read: full (method body)
1. Formulation: `E[exp(i t X)]` of a finite real random variable as a sum over outcomes with positive weight, accumulated as separate real and imaginary `math.fsum` parts; phase overflow raises `OverflowError`.
2. Time: O(|support|) per frequency t.
3. Memory: O(|support|).
4. Stability: `math.fsum` on both parts; non-finite frequency or value refused.
5. Evidence: `tests/test_generating_functions_and_protocols.py` (4 references) and `tests/test_random_variables.py`; kind of evidence not inspected.
6. Fourier route: FFT evaluation of the characteristic function on a regular frequency grid when the support is a lattice (the sum is then a discrete Fourier transform of the probability masses); conversely, FFT inversion recovers masses from CF values on a grid.
7. Appropriate: conditional; the support must be equally spaced and the grid of frequencies must match the transform, otherwise the direct sum is exact at arbitrary t.
8. Difficulty: medium (lattice detection, aliasing when frequencies exceed the lattice period).
9. Consumers: `plot_characteristic_function` in `src/uncertis/visualization/foundation_plots.py`; the method belongs to a class exported by `src/uncertis/stats/probability/__init__.py` (not re-checked).
10. Assumption changes: lattice support and a periodic frequency grid; the direct sum evaluates at any real t while the transform evaluates on a fixed grid and repeats periodically.

### `uncertis.stats.timeseries.unit_root.kpss_asymptotic_sf`
- Path: `src/uncertis/stats/timeseries/unit_root.py`
- Read: full
1. Formulation: upper tail of the KPSS limit law `Q = sum_k lambda_k Z_k^2` by Imhof's inversion `1/2 + (1/pi) int_0^inf sin theta(u) / (u rho(u)) du`, with the 50 largest eigenvalues explicit and the rest through their first three power sums, integrated by adaptive Gauss-Kronrod quadrature on six fixed panels from 0 to `1e5`, result clipped to `[0, 1]`.
2. Time: six panel quadratures, each with the adaptive node count times O(50) arctangent and logarithm evaluations per node.
3. Memory: O(1) beyond the eigenvalue tuple.
4. Stability: absolute tolerance `1e-12` and relative `1e-10` per panel; agreement with the closed-form Cramer-von Mises limit within `1e-9` is stated in the docstring for the level case; `math.fsum` sums.
5. Evidence: `tests/test_timeseries_extensions.py` (4 references; the module header names the Cramer-von Mises closed form as an oracle for the level KPSS statistic).
6. Fourier route: Gil-Pelaez or Imhof inversion of a characteristic function on a regular grid by FFT, which would give the whole distribution function at once on a grid.
7. Appropriate: no; a single tail probability by adaptive quadrature is accurate and bounded in cost, and a grid FFT inversion would add discretisation and truncation error.
8. Difficulty: medium.
9. Consumers: `kpss_test` in the same module; exported in `__all__` of `src/uncertis/stats/timeseries/__init__.py` (not re-checked).
10. Assumption changes: grid spacing and truncation of the integral define an error that the adaptive routine controls directly.

### `uncertis.stats.multivariate.ball_probability.gaussian_ball_probability`
- Path: `src/uncertis/stats/multivariate/ball_probability.py`
- Read: partial (docstring and the first part of the loop read; the end of the loop and the helpers `_validated_gaussian` and the chi-square distribution function were not read)
1. Formulation: `P(||X|| <= R)` for `X ~ N(mu, Sigma)` as a mixture of scaled central chi-square laws with weights `a_k >= 0` from a recursion on the eigenvalues of `Sigma` (Ruben-type series), with a rigorous truncation bound stated in the docstring.
2. Time: eigendecomposition of `Sigma` (library Jacobi routine) plus O(K n) for the recursion and O(K^2) for the convolution-type sum `sum_j d_j a_{k-j}`, with K up to `max_terms` (default 4000).
3. Memory: O(n + K).
4. Stability: all weights are non-negative so there is no cancellation; weights are rescaled to survive large offsets; `converged` is false when `max_terms` is reached.
5. Evidence: `tests/test_ball_probability.py` (independent oracles: values pinned from R `pchisq` with a noncentrality parameter, the isotropic closed form, a two-dimensional quadrature, one-dimensional normal distribution function, seeded Monte Carlo judged on its binomial standard error).
6. Fourier route: characteristic-function inversion (Imhof, Davies) of the quadratic form, which is a different method with no truncation bound.
7. Appropriate: no; the series carries a rigorous bound and avoids the oscillatory integral.
8. Difficulty: not applicable.
9. Consumers: `src/uncertis/engineering/risk/regions/ellipsoid.py`; exported in `__all__` of `src/uncertis/stats/multivariate/__init__.py`.
10. Assumption changes: not applicable.

### `uncertis.engineering.risk.safety.register.RiskRegister.exposure_distribution`
- Path: `src/uncertis/engineering/risk/safety/register.py`
- Read: full (method body)
1. Formulation: exact distribution of a total of independent risk impacts by repeated discrete convolution, with values added as `Fraction` of each float so equal totals merge exactly, support capped by `max_support` (default 200000).
2. Time: for each risk the product of the current support size and the number of atoms of the risk, so up to O(R S a) for R risks, support S and a atoms.
3. Memory: O(S) dictionary of `Fraction` keys.
4. Stability: exact rational addition of the values; continuous impacts refused (`TypeError`); support above the cap refused.
5. Evidence: `tests/test_risk_register_fmeca.py` (3 references; kind of evidence not inspected).
6. Fourier route: FFT convolution of probability masses when impact values lie on a common lattice.
7. Appropriate: no; exact rational support merging is the stated behaviour, and values need not be on a lattice.
8. Difficulty: medium (lattice detection and the loss of exact merging).
9. Consumers: none found by a search inside `src/uncertis` apart from the register class.
10. Assumption changes: lattice-valued impacts and floating-point masses; exactness of merged atoms would be lost.

### `uncertis.engineering.risk.hazard.fragility.annual_failure_frequency`
- Path: `src/uncertis/engineering/risk/hazard/fragility.py`
- Read: full
1. Formulation: the risk integral `lambda_F = int P(F | a) |d lambda(a)|` approximated by `sum_i P(F | sqrt(a_i a_{i+1})) (lambda(a_i) - lambda(a_{i+1}))` over hazard intervals plus an optional tail term; it is a Stieltjes sum, not a convolution of densities.
2. Time: O(number of hazard points) fragility evaluations.
3. Memory: O(number of hazard points).
4. Stability: validation of increasing levels and non-increasing rates; fragility values checked to lie in `[0, 1]`; `math.fsum`.
5. Evidence: `tests/test_risk_analysis.py` (6 references; kind of evidence not inspected).
6. Fourier route: none.
7. Appropriate: no.
8. Difficulty: not applicable.
9. Consumers: none found by a search inside `src/uncertis` apart from the module.
10. Assumption changes: none.

### `uncertis.stats.processes.continuous.CompoundPoissonProcess`
- Path: `src/uncertis/stats/processes/continuous.py`
- Read: partial (class docstring and header; the simulation and moment methods were not read)
1. Formulation: compound Poisson process `S(t) = sum_{i <= N(t)} J_i` with rate and a jump law that supplies `quantile`, `mean` and `variance`; jumps are drawn by inversion.
2. Time: not read.
3. Memory: not read.
4. Stability: not read.
5. Evidence: `tests/test_stochastic_processes.py` (2 references).
6. Fourier route: the distribution of `S(t)` has characteristic function `exp(rate t (phi_J(u) - 1))`, so a density or distribution function on a grid could be obtained by FFT inversion; the class exposes no such evaluation.
7. Appropriate: conditional, as a separate function; no change to the existing sampling methods.
8. Difficulty: medium (the jump law must supply a characteristic function or a gridded density).
9. Consumers: exported by `src/uncertis/stats/processes/__init__.py`; callers inside `src/uncertis` not checked.
10. Assumption changes: lattice or truncation and aliasing error of a gridded inversion.

## Kernel density estimation

### `uncertis.stats.descriptive.density.KernelDensity`
- Path: `src/uncertis/stats/descriptive/density.py`
- Read: partial (class docstring, `pdf`, `cdf`, `sf`, `quantile` (head), `grid`, and `gaussian_kde`; `mean`, `variance` and `draw` were not read)
1. Formulation: Gaussian kernel density estimate `f_h(x) = (1/(n h)) sum_i phi((x - x_i)/h)` on a sorted sample, with `cdf` and `sf` as averages of `Phi` via `erfc`, and `quantile` by Brent's method on the cdf (or on the survival function in the upper half).
2. Time: O(n) per `pdf`, `cdf` or `sf` evaluation, so O(n M) on an M-point grid; `quantile` costs O(n) per root-finder iteration.
3. Memory: O(n); `grid(size, extend)` is a linear grid of `size` points covering the sample plus or minus `extend h`.
4. Stability: `math.fsum` of exponentials; `erfc` keeps tail accuracy; no boundary correction or binning.
5. Evidence: `tests/test_descriptive.py`, `tests/test_distribution_extensions.py`, `tests/test_input_modeling_lab.py`, `tests/test_kde_bandwidth_selection.py`; the last compares bandwidth and score values with R `stats` (the class itself is not named in any test file).
6. Fourier route: binned FFT KDE on a regular grid (linear binning of the sample, Gaussian smoothing by FFT convolution), the standard approximation for density evaluation on grids.
7. Appropriate: conditional; the library's grid consumers evaluate `pdf` on regular grids of 128 to 2048 points (`grid` default 128), but the result would change from exact to binned, and arbitrary-point evaluation is also supported.
8. Difficulty: medium (bin count, kernel truncation, and interpolation back to arbitrary points).
9. Consumers: `_KernelDelta` in `src/uncertis/uq/sensitivity/moment_independent.py` (pooled and per-class densities on a regular grid for the Borgonovo delta), `plot_distribution_comparison` in `src/uncertis/visualization/statistics_plots.py` (violin outlines on `grid(160)`); exported by `src/uncertis/stats/descriptive/__init__.py`.
10. Assumption changes: binning error of order of the bin width relative to `h` and kernel truncation at several bandwidths; a regular evaluation grid; results no longer bit-identical to the direct sum.

### `uncertis.stats.descriptive.bandwidth_selection.select_kde_bandwidth`
- Path: `src/uncertis/stats/descriptive/bandwidth_selection.py`
- Read: partial (`_pair_squares`, `_row_squares`, `_loo_terms`, `_ucv_terms`, `_bcv_terms` and `_maximize_log_bandwidth` read; the body of `select_kde_bandwidth` and `oversmoothed_bandwidth` were not)
1. Formulation: bandwidth by leave-one-out likelihood, unbiased cross-validation or biased cross-validation, each evaluated exactly over all pairwise squared distances on a log-spaced grid of 41 bandwidths followed by Brent refinement of the derivative.
2. Time: O(grid_size n^2) kernel evaluations per selection (the module docstring states O(n^2) per criterion evaluation).
3. Memory: dense list of the n(n-1)/2 pair squares (UCV and BCV) or an n x (n-1) row table (likelihood).
4. Stability: sums shifted by the smallest distance to avoid underflow; terms beyond `_DELMAX` skipped for UCV and BCV; analytic derivatives in `log h`.
5. Evidence: `tests/test_kde_bandwidth_selection.py` (independent oracle: values from R 4.6.2 `bw.ucv`, `bw.bcv` and score routines, closed forms for two and three points, exact integrated squared errors of Gaussian mixtures in a seeded simulation); `tests/test_r_parity.py`.
6. Fourier route: binned pair-distance counts (as in R) turn UCV and BCV into a one-dimensional convolution of a count histogram with a kernel, which an FFT evaluates for all bandwidths.
7. Appropriate: conditional; it removes the O(n^2) cost for large n, but the result becomes the binned value and the R-parity tests compare with R values whose binning tolerance is stated in the tests (not inspected).
8. Difficulty: medium.
9. Consumers: `gaussian_kde_multivariate` uses the same maximiser; exported in `__all__` of `src/uncertis/stats/descriptive/__init__.py`.
10. Assumption changes: exact pair sums replaced by binned counts, with binning error and the choice of bin count; derivative expressions would need the same binned form.

### `uncertis.stats.descriptive.bandwidth_selection.kde_ucv`
- Path: `src/uncertis/stats/descriptive/bandwidth_selection.py`
- Read: partial (`_ucv_terms` read; the public wrapper's body was not)
1. Formulation: unbiased (least-squares) cross-validation score `UCV(h)` as a sum over all pairs of `exp(-s/4) - sqrt(8) exp(-s/2)` with `s = D^2/h^2`, plus constants, with its derivative in `log h`.
2. Time: O(n^2) per bandwidth.
3. Memory: O(n^2) pair squares.
4. Stability: pairs with `s >= _DELMAX` skipped; `math.fsum`.
5. Evidence: `tests/test_kde_bandwidth_selection.py` (3 references; R `bw.ucv` score oracle named in the module header).
6. Fourier route: binned FFT evaluation of the pair sum over a bandwidth grid, as in the note for `select_kde_bandwidth`.
7. Appropriate: conditional.
8. Difficulty: medium.
9. Consumers: `select_kde_bandwidth` (same module); exported in `__all__` of `src/uncertis/stats/descriptive/__init__.py`.
10. Assumption changes: as for `select_kde_bandwidth`.

### `uncertis.stats.descriptive.bandwidth_selection.kde_bcv`
- Path: `src/uncertis/stats/descriptive/bandwidth_selection.py`
- Read: partial (`_bcv_terms` read; the public wrapper's body was not)
1. Formulation: biased cross-validation score `BCV(h)` as a pair sum of `exp(-s/4)(s^2 - 12 s + 12)` with its derivative in `log h`.
2. Time: O(n^2) per bandwidth.
3. Memory: O(n^2).
4. Stability: as for `kde_ucv`.
5. Evidence: `tests/test_kde_bandwidth_selection.py` (2 references; R `bw.bcv` oracle named in the module header).
6. Fourier route: as for `kde_ucv`.
7. Appropriate: conditional.
8. Difficulty: medium.
9. Consumers: `select_kde_bandwidth`; exported in `__all__` of `src/uncertis/stats/descriptive/__init__.py`.
10. Assumption changes: as for `kde_ucv`.

### `uncertis.stats.descriptive.bandwidth_selection.kde_loo_log_likelihood`
- Path: `src/uncertis/stats/descriptive/bandwidth_selection.py`
- Read: partial (`_loo_terms` read; the public wrapper's body was not)
1. Formulation: leave-one-out log-likelihood `sum_i log((1/(n-1)) sum_{j != i} phi_h(x_i - x_j))` computed with a shift by the nearest distance per row, with its derivative in `log h`.
2. Time: O(n^2) per bandwidth.
3. Memory: O(n^2) row table.
4. Stability: log-sum-exp style shift; no underflow; `math.fsum`.
5. Evidence: `tests/test_kde_bandwidth_selection.py` (7 references; a direct R implementation named in the module header and closed forms for two and three points), `tests/test_input_modeling_lab.py`.
6. Fourier route: binned convolution as above; the shifted log-sum-exp form does not map onto a plain convolution.
7. Appropriate: no; per-row logarithms of sums make the likelihood less suited to a binned convolution than UCV and BCV.
8. Difficulty: high.
9. Consumers: `select_kde_bandwidth`; exported in `__all__` of `src/uncertis/stats/descriptive/__init__.py`.
10. Assumption changes: not applicable.

### `uncertis.stats.descriptive.multivariate_density.MultivariateKernelDensity`
- Path: `src/uncertis/stats/descriptive/multivariate_density.py`
- Read: partial (module docstring and the structure of the log-density and whitening code not read line by line)
1. Formulation: Gaussian kernel density with kernel covariance `h^2 R` on whitened data, evaluated by shifted log-sum-exp over all kernel centres.
2. Time: O(N d) per query point; O(N^2 d) for the all-pairs distances of the leave-one-out path.
3. Memory: O(N d); the leave-one-out path builds an N x N table of distances.
4. Stability: Cholesky of the sample covariance; shifted log-sum-exp.
5. Evidence: `tests/test_kde_bandwidth_selection.py` (tensor Simpson integral of the density, per the module header; the class name itself is not matched in tests).
6. Fourier route: binned FFT KDE on a regular multi-dimensional grid; the cost of the grid grows with dimension, so the route is useful for d of one or two.
7. Appropriate: no for typical use in more than two dimensions; conditional for d of one or two.
8. Difficulty: high.
9. Consumers: exported by `src/uncertis/stats/descriptive/__init__.py`; callers inside `src/uncertis` not found by the search run for this entry.
10. Assumption changes: a full-covariance kernel needs whitening before binning; binning error grows with dimension.

## Inverse heat conduction

The slab model in `heat_flux.py` has embedded sensors, a convective or insulated back face and a non-uniform material description (`SlabProperties`); it is a time-marching model with a single flux-to-temperature map that is time-invariant.

### `uncertis.inverse.identification.heat_flux.SlabFluxOperator`
- Path: `src/uncertis/inverse/identification/heat_flux.py`
- Read: partial (class docstring, `_march`, `_forward`, the head of `_transpose`, `step_response`, `sensitivity_matrix`, `impulse_coefficients`; the constructor and `energy_balance` were not read in full)
1. Formulation: linear map from `n_q` piecewise-constant surface fluxes to sensor temperature rises, by implicit-Euler finite-volume marching with a pre-factored tridiagonal matrix (one tridiagonal solve per time step); `rmatvec` is the exact transpose by a backward recursion with the same factorisation.
2. Time: O(K nx) per `matvec` or `rmatvec`, with K = flux intervals times substeps and nx cells.
3. Memory: O(nx) for the march plus the output; the dense sensitivity matrix, when requested, is `(n_reads n_sensors) x n_q`.
4. Stability: implicit Euler is unconditionally stable; the transpose is exact for the discrete map (stated in the docstring), which a Fourier route would not reproduce.
5. Evidence: `tests/test_heat_conduction_inverse.py`, `tests/test_ihcp_sensor_design.py`, `tests/test_hot_path_equivalence_wave4.py` (the last pins equivalence of the hot path; its exact assertions were not inspected).
6. Fourier route: because the map is time-invariant with `sample_every = 1`, its dense form is a block lower-triangular Toeplitz matrix of impulse coefficients (the code builds it from one forward run); `matvec` and `rmatvec` could be evaluated as causal convolution and correlation with the impulse coefficients by FFT, in O(n_q log n_q) per sensor.
7. Appropriate: conditional; the march costs O(K nx) already and carries exact-transpose and energy-balance semantics, so a convolution route pays only when nx times substeps greatly exceeds log n_q and requires `sample_every = 1`.
8. Difficulty: medium (the step response must be precomputed, and the exact transpose becomes a correlation).
9. Consumers: `src/uncertis/measurement/design/optimal/heat_flux_sensors.py`; `tikhonov_flux_estimate`, `cgls_flux_estimate`, `beck_sequential_estimate`, `bayesian_flux_posterior` in the same module; exported by `src/uncertis/inverse/__init__.py`.
10. Assumption changes: time invariance, `sample_every = 1`, linear truncation of the impulse response to the record length, and results that agree with the march only to rounding.

### `uncertis.inverse.identification.heat_flux.SlabFluxOperator.sensitivity_matrix`
- Path: `src/uncertis/inverse/identification/heat_flux.py`
- Read: full
1. Formulation: dense block lower-triangular Toeplitz matrix with entry `phi_s(m - j)` for `j <= m`, built from one step-response run and the differenced impulse coefficients, rows ordered time-major.
2. Time: one forward run plus O(n_reads n_sensors n_q) to fill the dense tuple of tuples.
3. Memory: O(n_reads n_sensors n_q).
4. Stability: differencing of the step response; no check of cancellation.
5. Evidence: `tests/test_heat_conduction_inverse.py` and `tests/test_ihcp_sensor_design.py` (references not individually counted).
6. Fourier route: keep only the first block column and use FFT block-Toeplitz products instead of the dense matrix; this is the route for the dense consumers below.
7. Appropriate: conditional; the dense matrix is required by the dense Tikhonov and Bayesian routines, which need full factorisations, so an FFT product helps only if those are replaced by iterative solvers.
8. Difficulty: medium.
9. Consumers: `_dense_operator` in the same module, used by `tikhonov_flux_estimate` and `bayesian_flux_posterior`; `src/uncertis/measurement/design/optimal/heat_flux_sensors.py`.
10. Assumption changes: exact dense factorisations replaced by iterative solves with a tolerance.

### `uncertis.inverse.identification.heat_flux.beck_sequential_estimate`
- Path: `src/uncertis/inverse/identification/heat_flux.py`
- Read: partial (`_beck_core` read in full; the wrapper `beck_sequential_estimate` and `_check_beck_operator` read by signature only)
1. Formulation: Beck's sequential function-specification estimate; for each flux interval a scalar least-squares fit to the residual over `future` readings, followed by subtraction of the new flux's impulse response from the predicted data.
2. Time: O(n_q future n_s) for the fits plus O(n_q^2 n_s) for the update loop over all later readings.
3. Memory: O(n_q n_s).
4. Stability: raises `ValueError` when a stage has zero sensitivity; the update is the exact sequential subtraction.
5. Evidence: `tests/test_heat_conduction_inverse.py` (references not individually counted; `tests/test_ihcp_sensor_design.py` also references the module).
6. Fourier route: the update loop accumulates a causal convolution of the fluxes with the impulse coefficients; because each flux depends on the preceding residual it is inherently sequential, so an FFT convolution applies only to non-sequential rewrites (online block methods).
7. Appropriate: no; the algorithm is sequential and the update cost is a small fraction at the sizes used in the module's examples (not measured).
8. Difficulty: high.
9. Consumers: exported by `src/uncertis/inverse/__init__.py`; `beck_linear_map` and `beck_noise_gain` apply the same core to unit vectors in the same module.
10. Assumption changes: a block-online reformulation changes the estimator's definition.

### `uncertis.inverse.identification.heat_flux.beck_linear_map`
- Path: `src/uncertis/inverse/identification/heat_flux.py`
- Read: partial (signature and docstring only; the body applies `_beck_core` column by column by structure)
1. Formulation: dense matrix of the linear sequential estimator, obtained by applying `_beck_core` to unit data vectors.
2. Time: O(n_reads n_s) applications of the O(n_q^2 n_s) core, so O(n_q^3 n_s^2) overall (inferred from the core's cost; the body was not read).
3. Memory: dense `n_q x (n_reads n_s)`.
4. Stability: as the core.
5. Evidence: `tests/test_heat_conduction_inverse.py` (references not individually counted).
6. Fourier route: none beyond the core.
7. Appropriate: no.
8. Difficulty: not applicable.
9. Consumers: `beck_noise_gain` in the same module.
10. Assumption changes: none.

### `uncertis.inverse.identification.heat_flux.tikhonov_flux_estimate`
- Path: `src/uncertis/inverse/identification/heat_flux.py`
- Read: partial (signature, docstring and the head of the body; the regularisation-path call and the selection logic were not read)
1. Formulation: whole-domain Tikhonov estimate with identity or first-difference penalty on a logarithmic grid of regularisation parameters by GCV, the discrepancy principle or the L-curve, using the dense matrix of the operator and `regularization_path` from `uncertis.inverse.linear.parameter_selection`.
2. Time: dominated by a dense factorisation of the `m x n` matrix (not read in detail), plus the path over the parameter grid.
3. Memory: dense `m x n`.
4. Stability: returns `None` with a status when no admissible parameter exists; nothing is substituted.
5. Evidence: `tests/test_heat_conduction_inverse.py` (references not individually counted).
6. Fourier route: block-Toeplitz structure of the operator allows FFT products if the solve is replaced by an iterative method; the SVD-based path and GCV need the full decomposition.
7. Appropriate: no for the dense form; the SVD-based selection rules depend on singular values.
8. Difficulty: high.
9. Consumers: exported by `src/uncertis/inverse/__init__.py`; callers inside `src/uncertis` not checked.
10. Assumption changes: GCV and the L-curve would lose their exact definitions under an iterative solver.

### `uncertis.inverse.identification.heat_flux.cgls_flux_estimate`
- Path: `src/uncertis/inverse/identification/heat_flux.py`
- Read: partial (signature and docstring; the iteration body was not read)
1. Formulation: CGLS from zero with the discrepancy principle as stopping rule, using only operator actions `matvec` and `rmatvec`; the iteration number is the regularisation parameter.
2. Time: one `matvec` and one `rmatvec` per iteration, up to `2 n_q` iterations by default.
3. Memory: O(n_q + m) vectors.
4. Stability: reports `status = "discrepancy_unmet"` instead of hiding a missed target.
5. Evidence: `tests/test_heat_conduction_inverse.py` (references not individually counted).
6. Fourier route: each iteration applies the operator; the FFT-convolution route of `SlabFluxOperator` would be the place it enters, without any change to CGLS.
7. Appropriate: conditional, as for `SlabFluxOperator`.
8. Difficulty: low once the operator route exists.
9. Consumers: exported by `src/uncertis/inverse/__init__.py`.
10. Assumption changes: as for `SlabFluxOperator`; CGLS stopping depends on exact residual norms, so rounding differences would shift the stopping iteration only at ties.

### `uncertis.inverse.identification.heat_flux.matern_covariance`
- Path: `src/uncertis/inverse/identification/heat_flux.py`
- Read: full
1. Formulation: dense Matern covariance (smoothness 1/2, 3/2 or 5/2) at the interval midpoint times, entry by entry from `|t_i - t_j| / l`.
2. Time: O(n^2) kernel evaluations, with no use of the symmetry.
3. Memory: dense n x n tuple of tuples.
4. Stability: direct evaluation of closed forms; no shortcuts.
5. Evidence: `tests/test_heat_conduction_inverse.py` and `tests/test_measurement_reverting_trend_gibbs_matern.py` (kind of evidence not inspected).
6. Fourier route: the covariance is Toeplitz on uniformly spaced midpoint times (it depends only on the lag), so a circulant embedding supports FFT products and FFT sampling; nothing in the function requires uniform times, and the code accepts any increasing or unsorted `times`.
7. Appropriate: conditional; with uniform intervals the structure is exact, and the dense posterior then needs only matrix-vector products if solved iteratively.
8. Difficulty: medium.
9. Consumers: `bayesian_flux_posterior` in the same module; exported by `src/uncertis/inverse/__init__.py`.
10. Assumption changes: uniform spacing, and positive semidefiniteness of the circulant embedding when sampling.

### `uncertis.inverse.identification.heat_flux.bayesian_flux_posterior`
- Path: `src/uncertis/inverse/identification/heat_flux.py`
- Read: full (function body)
1. Formulation: exact linear-Gaussian posterior of the flux under a Matern prior, passed to `linear_gaussian_posterior` with dense operator, scaled-identity noise and dense prior covariance, returning the mean, marginal standard deviations, a pointwise band and the log evidence.
2. Time: dense; the cost of `linear_gaussian_posterior` for an m x n operator (not read), with O(n^2) for the prior and O(n^3) for the factorisation.
3. Memory: dense n x n prior and posterior matrices.
4. Stability: negative marginal variances from cancellation raise `ValueError`.
5. Evidence: `tests/test_heat_conduction_inverse.py`, `tests/test_hot_path_equivalence_wave4.py`.
6. Fourier route: iterative evaluation with FFT products of the Toeplitz prior and of the block-Toeplitz operator; the marginal variances and the log evidence need extra machinery (trace and log-determinant estimators).
7. Appropriate: no at the sizes where dense factorisation is feasible; exact variances and evidence are part of the return value.
8. Difficulty: high.
9. Consumers: `select_gp_hyperparameters` in the same module; exported by `src/uncertis/inverse/__init__.py`.
10. Assumption changes: exact marginal variances and evidence become stochastic estimates.

### `uncertis.inverse.forward.heat.HeatEquation1D`
- Path: `src/uncertis/inverse/forward/heat.py`
- Read: partial (module docstring and `heat_semigroup_singular_values`; the operator classes were not read in full)
1. Formulation: matrix-free linear operator from the initial temperature of `u_t = kappa u_ss` on `(0, L)` with zero Dirichlet values to observations, by implicit-Euler or Crank-Nicolson stepping with one tridiagonal solve per step; `rmatvec` is the exact transpose.
2. Time: O(N n) for N time steps and n interior nodes.
3. Memory: O(n).
4. Stability: both schemes are unconditionally stable for this problem (stated in the docstring); Crank-Nicolson yields non-decaying alternating modes on nonsmooth data.
5. Evidence: `tests/test_heat_models.py`, `tests/test_approximation_error.py`, `tests/test_hot_path_equivalence_wave4.py`.
6. Fourier route: the second-difference matrix has sine eigenvectors (stated in the module and used for the closed-form singular values), so a discrete sine transform diagonalises each step: one DST, a pointwise multiplication by `g(mu_k dt)^N` and an inverse DST give the final-time map without stepping.
7. Appropriate: yes for the final-time map when observations are linear functionals of the final state and nodes are uniform; no for general observation times, which need each step's output.
8. Difficulty: medium.
9. Consumers: `src/uncertis/inverse/benchmarks/imaging_pde.py`; exported by `src/uncertis/inverse/__init__.py`.
10. Assumption changes: constant coefficients, zero Dirichlet boundaries (a different boundary condition changes the transform type), a uniform grid, and the loss of an exact discrete transpose by stepping (it would instead be the same transform).

### `uncertis.inverse.forward.heat.heat_semigroup_singular_values`
- Path: `src/uncertis/inverse/forward/heat.py`
- Read: partial (signature and docstring; the body was not read)
1. Formulation: closed-form singular values `|g(mu_k dt)|^N` of the discrete final-time heat map, with `mu_k = 4 kappa / h^2 sin^2(k pi h / (2 L))`, sorted in descending order.
2. Time: O(n log n) for the sort of n closed-form values (body not read).
3. Memory: O(n).
4. Stability: closed form.
5. Evidence: `tests/test_heat_models.py` (stated in the module docstring as the home of the verified amplification-factor facts).
6. Fourier route: this is the existing spectral (sine-mode) description of the operator; no further route is needed.
7. Appropriate: not applicable.
8. Difficulty: not applicable.
9. Consumers: exported by `src/uncertis/inverse/__init__.py`; callers inside `src/uncertis` not checked.
10. Assumption changes: not applicable.

### `uncertis.inverse.forward.elliptic.EllipticDiffusion1D`
- Path: `src/uncertis/inverse/forward/elliptic.py`
- Read: partial (module docstring and the tridiagonal-solver header; the class body was not read)
1. Formulation: `-(k u')' = q` with cell-wise log-conductivity parameters, harmonic-mean face conductances and an exact Thomas-algorithm solve; tangent and adjoint share one stored factorisation.
2. Time: O(n) per solve.
3. Memory: O(n).
4. Stability: symmetric positive definite tridiagonal system; exact derivatives of the discrete model.
5. Evidence: tests not searched for this class.
6. Fourier route: none; the coefficient `k` varies from cell to cell, so no transform diagonalises the operator, and the tridiagonal solve is already linear in n.
7. Appropriate: no.
8. Difficulty: not applicable.
9. Consumers: `adjoint_gradient` and the Gauss-Newton solvers of `src/uncertis/inverse`; not checked in detail.
10. Assumption changes: not applicable.

### `uncertis.inverse.forward.elliptic_2d.EllipticDiffusion2D`
- Path: `src/uncertis/inverse/forward/elliptic_2d.py`
- Read: partial (module docstring only)
1. Formulation: cell-centred five-point finite-volume solve of `-div(k grad u) = q` on a rectangle with homogeneous Dirichlet values, using Jacobi-preconditioned conjugate gradients without forming the matrix or a banded Cholesky factorisation, with exact tangent and adjoint derivatives.
2. Time: not read; banded Cholesky cost follows from bandwidth `nx` (stated); CG cost per iteration is one operator application.
3. Memory: O(nx ny) for CG; the banded factor is O(nx nx ny).
4. Stability: true residual recomputed after each solve and failed solves reported.
5. Evidence: `tests/test_pde_models_2d.py` (named by a search; contents not inspected).
6. Fourier route: a DCT-based preconditioner for the constant-coefficient Laplacian is possible; the model itself has variable coefficients `k_p`, so a direct spectral solve does not apply.
7. Appropriate: conditional; only as a preconditioner for large grids.
8. Difficulty: medium.
9. Consumers: the nonlinear Gauss-Newton solvers through the `DifferentiableForward` protocol; not checked in detail.
10. Assumption changes: a preconditioner leaves the solution unchanged but changes iteration counts, which the module records.

## Spectral differentiation and transform-diagonalisable operators outside the signal and dynamics packages

A search for definitions with names matching derivative, differentiation, gradient, Laplacian, Poisson, Helmholtz, DST and DCT outside `measurement/signal`, `measurement/dynamics` and `numerics/transforms` found only finite-difference and autodiff routines for parameter sensitivities (for example `semi_major_axis_gradient`, `form_sensitivities_finite_difference`, `adjoint_gradient`), none of which differentiates a sampled periodic or smooth signal by transform. The entries below are the grid operators and sine- or cosine-diagonalisable structures found elsewhere; the Gaussian-prior and random-field classes that use a DST or DCT are listed under their own heading earlier in this document.

### `uncertis.numerics.linalg.operators.FirstDifferenceOperator`
- Path: `src/uncertis/numerics/linalg/operators.py`
- Read: full (class)
1. Formulation: forward first difference operator on a uniform vector (see its entry in the linear operator section).
2. Time: O(n) per application.
3. Memory: O(n).
4. Stability: exact subtraction.
5. Evidence: see the entry in the linear operator section.
6. Fourier route: spectral differentiation would replace the difference by multiplication with `i k` in the transform domain for smooth periodic data; the operator here is the exact discrete difference used as a penalty and in adjoint tests.
7. Appropriate: no; the finite difference is exact for its purpose and linear in n.
8. Difficulty: not applicable.
9. Consumers: see the entry in the linear operator section.
10. Assumption changes: a spectral derivative assumes periodic or smooth data and changes the nullspace and the transpose.

### `uncertis.numerics.linalg.operators.GridGradientOperator`
- Path: `src/uncertis/numerics/linalg/operators.py`
- Read: full (class)
1. Formulation: forward-difference gradient on a two-dimensional grid (see its entry in the linear operator section).
2. Time: O(nx ny) per application.
3. Memory: O(nx ny).
4. Stability: exact subtraction.
5. Evidence: see the entry in the linear operator section.
6. Fourier route: as for `FirstDifferenceOperator`.
7. Appropriate: no.
8. Difficulty: not applicable.
9. Consumers: see the entry in the linear operator section.
10. Assumption changes: as for `FirstDifferenceOperator`.
