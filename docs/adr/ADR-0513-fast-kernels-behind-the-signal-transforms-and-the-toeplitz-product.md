# ADR-0513: Fast kernels behind the signal transforms and the Toeplitz product

- Status: Accepted
- Date: 2026-12-08

## Context

ADR-0510 built a transform of any length and left the selectors of
`measurement.signal` as they were: `"auto"` meant the radix-2 kernel for a
power of two and the defining sum, `N^2` operations, for every other
length. Its item 8 named the reason: moving `"auto"` to the fast kernels
changes the last digits at every call site and is a decision of its own.
This record takes it.

The call sites are twenty, all with the default selector, in eight modules:
`measurement.signal.signal` (2), `spectral` (5), `multitaper` (1),
`multitaper_line_jackknife` (1), `spectral_adaptive` (1), and
`measurement.dynamics.deconvolution_regularized` (5), `timing_transient`
(2), `timing_uncertainty` (3). They are the Welch and multitaper
estimators, the cross-spectrum, the short-time transform and its inverse,
the Wiener deconvolution, the spectral derivative and the periodic shift.

The second consumer is
`measurement.inference.structured_covariance.SymmetricToeplitz.apply`, the
product of a symmetric Toeplitz covariance with a vector by the defining
double sum.

Measuring the call sites before the change found one defect in the
existing code. Severity follows ADR-0481.

1. **`SymmetricToeplitz.apply` returned `inf` for finite input (P0).**
   `SymmetricToeplitz([1e200, 1e200]).apply([1e200, 1e200])` returned
   infinite entries with no exception. The entries are not binary64
   numbers, so the answer is a refusal. It is the class of items 1 and 2
   of ADR-0510, in another function.

The same measurement showed a property that the new kernels would have
lost. With the defining sum and `math.fsum`, the spectrum of a real record
was Hermitian exactly (`X_(N-k) == conj(X_k)` bit for bit, a real bin 0 and
a real Nyquist bin), and the inverse of such a spectrum had zero imaginary
parts. The complex fast kernel gives these to rounding only. With it, the
Nyquist bin of a real record had an imaginary part of the order of `1e-16`,
and the phase of one cross-spectrum estimate at that bin moved from `+pi`
to `-pi`. Nothing was wrong beyond rounding, and a phase at the branch cut
is not a stable number; but an exact symmetry that callers could rely on
would have become an approximate one. Items 2 and 3 of the Decision keep
it.

## Decision

1. **`"auto"` of `dft`, `idft` and `rfft` in `measurement.signal` is the
   planned kernel of `numerics.transforms` at every length that is not a
   power of two.** A power of two keeps the radix-2 kernel, so every result
   at such a length is bit for bit what it was. `"fft"` still means the
   radix-2 kernel and refuses other lengths; `"direct"` is still the
   defining sum. The messages of the refusals are unchanged.
2. **A real record takes the real transform and its spectrum is completed
   by conjugation.** Under `"auto"`, when every sample has a zero imaginary
   part, `dft` computes the half spectrum with the real-input kernel and
   mirrors it, so `X_(N-k) == conj(X_k)` exactly and bins 0 and `N / 2` are
   real, as before.
3. **A spectrum that is Hermitian exactly takes the real inverse.** Under
   `"auto"`, when bin 0 and the Nyquist bin are real and every pair is
   conjugate bit for bit, `idft` computes the real inverse and returns it
   with zero imaginary parts. Any other spectrum takes the complex inverse.
4. **`SymmetricToeplitz.apply` is the product of
   `numerics.transforms.ToeplitzOperator`**, built on first use and kept.
   Below the crossover of the work model the operator runs the defining
   sum, and the result is bit for bit the previous one; above it, two
   transforms. A product that binary64 cannot hold raises `OverflowError`.
   `solve`, `log_det`, `diagonal` and `to_dense` are unchanged: the solve
   is still the Levinson recursion.
5. **What is not moved.** `stats.timeseries.descriptive.autocovariance`,
   the autocovariances of the effective-sample-size estimators and
   `numerics.linalg.Convolution1DOperator` keep their loops. Each is a
   record of its own, with its own measurement of the digits that change.

## Consequences

- The estimators above cost `O(N log N)` per transform at every length.
  The times measured before and after are in
  `docs/research/fourier-stage-b-report.md`.
- Results at lengths that are not a power of two change in their last
  digits (table below). No result changes by more than `9e-16` of the
  largest value of its output in the measurements made. Results at powers
  of two do not change.
- Per-bin accuracy changes in kind. The defining sum bounded the error of
  a bin by the rounding of that bin's own terms; the fast kernels bound it
  normwise. A bin far below the largest one is now resolved to the
  rounding of the whole record and not of itself. `method="direct"`
  remains for the caller that needs the former.
- Quantities that are themselves rounding errors are not stable under the
  change: the energy residual of `parseval_residual` was `0` or one unit
  in the last place of the energy before and is one such unit, of either
  sign, after.
- `SymmetricToeplitz.apply` raises `OverflowError` where it returned
  `inf`.
- The transform of the generating sequence is kept by the Toeplitz object
  after its first product: `O(n)` further memory.

## Verification

"Before" is the tree preceding this record; the calls were run against
both trees by one script, on seeded records (a sum of two sinusoids and
Gaussian noise).

| Output | Lengths | Largest change, relative to the largest value of the output |
|---|---|---|
| `dft`, `idft`, `rfft` | 3, 12, 100, 250, 1000 | `3.0e-16` |
| `welch_psd` | the same | `3.3e-18` |
| `cross_spectrum` | the same | `5.7e-17` |
| `spectral_derivative`, `periodic_shift` | 3, 99, 251, 999 | `8.7e-16` |
| the same, even lengths 12, 100, 250, 1000 | | refused before and after, same message |
| `multitaper_psd`, `slepian_multitaper_psd` | 100, 250 | `1.7e-18` |
| `adaptive_multitaper_psd`, `jackknife_multitaper_psd` | 100, 250 | `1.1e-16` |
| `stft` | 100, 250 | `2.0e-17` |
| `wiener_deconvolution` | 100, 250 | `3.6e-16` |
| `SymmetricToeplitz.apply` | 8 | `0` (bit for bit) |
| `SymmetricToeplitz.apply` | 100, 600, 2000 | `7.1e-16` |
| `SymmetricToeplitz([1e200, 1e200]).apply([1e200, 1e200])` | 2 | `inf` entries before, `OverflowError` after |

The even-length refusals are those of a record with content at the Nyquist
bin; the threshold of that refusal is `1e-9` of the largest bin, far above
the changes in the table, and a test checks that the rounding of the fast
kernel at that bin is not taken for content.

- `tests/test_assurance_fourier_consumers.py`, 19 tests, written before
  the change: 4 failed and 13 passed on the previous tree; the two tests of
  the exact symmetries (last paragraph of the Context) were written when the first
  measurement showed the loss and failed on the first version of the
  change. All 19 pass. They compare awkward lengths with the exact
  reference of `tests/fourier_reference.py`, pin the three selectors, the
  exact symmetries, the bit-for-bit result at powers of two and at small
  Toeplitz orders, the transform route of the product against exact rows,
  `T (T^-1 b) = b` with the Levinson solve, and the refusals.
- The 24 test files that exercise the call sites were run before the
  change (677 passed, 1 skipped) and after it; no threshold of an existing
  test was changed. The whole suite on the final tree is reported in
  `docs/research/fourier-stage-b-report.md`.
- Mutants: 7 registered in `tools/mutation_check.py` (`adr0513_*`), and
  the selector mutant of ADR-0510 rewritten for the new meaning.
  They are: `"auto"` staying the defining sum, a power of two leaving the
  radix-2 kernel, a real record taking the complex kernel, the mirrored
  half not conjugated, the mirrored half repeating the Nyquist bin, the
  inverse taking equal real parts for a Hermitian spectrum, and the
  Toeplitz product staying the direct sum. All 7 are killed, and so are
  the two mutants of ADR-0510 whose text this record changed (the selector
  and the inverse wrapper), after they were pointed at the present text.
- Formal verification: none for this record.

## References

- [EQ-MEAS-SIG-001] and [EQ-MEAS-COV-003], whose entries state the routes;
  [EQ-NUM-FFT-006] for the real transform; [EQ-NUM-TOEP-001] for the
  product.
- ADR-0510, item 8, for the decision deferred to this record; ADR-0511 and
  ADR-0512 for the kernels; ADR-0481 for the severity scale.
