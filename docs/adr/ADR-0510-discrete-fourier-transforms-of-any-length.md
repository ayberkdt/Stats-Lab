# ADR-0510: Discrete Fourier transforms of any length

- Status: Accepted
- Date: 2026-12-08

## Context

The library had one discrete Fourier transform, in
`measurement.signal`: a radix-2 routine for lengths that are a power of two
and the defining sum, `N^2` operations, for every other length. Twenty
call sites in eight modules of `measurement.signal` and
`measurement.dynamics` use it, all with the default selector, so a
transform of 1000 samples cost a million complex products where one of
1024 samples cost about five thousand butterflies. The inventory of every function that computes or could use a
transform is in `docs/research/fourier-infrastructure-ledger.md` (152
entries); the sources read for the algorithms are in
`docs/research/fourier-literature-review.md`.

A transform of any length is infrastructure for more than spectral
estimation (products with circulant and Toeplitz matrices, autocovariances,
convolutions, sampling of stationary fields), so it belongs in `numerics`,
below the packages that would use it, and needs a reference that does not
share its code.

Writing the tests for the edge of the binary64 range found three defects in
the existing routine. Each was reproduced on the previous code before any
change and has a test that fails on it
(`tests/test_assurance_fourier_scale.py`: 4 failed, 5 passed before; all
pass after). Severity follows ADR-0481: P0 is a wrong answer reported as
success, P1 a wrong answer or a false refusal in ordinary use, P2 a loss of
accuracy or a misleading report, P3 a malformed-input or documentation
matter.

1. **`dft` returned `inf` and `nan` for finite input (P0).**
   `dft([1e308] * 4)` returned `((inf+nanj), 0j, (nan+nanj), 0j)` and
   `dft([max, max])` returned `((inf+0j), 0j)`, with no exception; the
   docstring names none. Bin 0 of the first call is `4e308`, which is not a
   binary64 number, so the answer is a refusal; bin 2 is exactly zero and
   `nan` was returned for it. It needs samples within a factor `N` of the
   largest double, which is why it is rare; it is a P0 because nothing in
   the result says that it is not a spectrum.
2. **`idft` returned `inf` and `nan` where the result is a double (P0).**
   `idft([max, max])` returned `((inf+nanj), 0j)`; the exact inverse is
   `(max, 0)`. The sum was formed before the division by `N`. The same for
   `idft([max] * 3)`.
3. **`rfft` returned a Nyquist bin with an imaginary part (P3).** Its
   docstring says that bin `N / 2` of an even length is real. For an even
   length that is not a power of two the bin came from the defining sum
   with rounded roots, and for six samples it was
   `3.25 - 1.5e-16j`. The size is that of rounding; the statement was
   false.

## Decision

1. **A package `uncertis.numerics.transforms`, layer 0, experimental.**
   It exports `fft`, `ifft`, `rfft`, `irfft`, `plan_fft`, `plan_rfft`,
   `TransformPlan`, `RealTransformPlan`, `PlanCacheInfo`,
   `plan_cache_info`, `clear_plan_cache` and the tuples `METHODS`, `NORMS`,
   `BACKENDS`, `ACCURACIES`. The convention is that of [EQ-MEAS-SIG-001]:
   `X_k = sum_n x_n exp(-2 pi i k n / N)`, no factor on the forward
   transform by default. `norm` is `"backward"`, `"ortho"` or `"forward"`
   [EQ-NUM-FFT-001]. `irfft` takes the signal length as a required
   argument, because `m` bins belong to a signal of `2 m - 2` or of
   `2 m - 1` samples. The core needs only the standard library.
2. **Four kernels and a selector that is honoured or refused.**
   `"radix2"` (powers of two), `"mixed_radix"` (an iterative decimation in
   time over the factors of `N`, radix 4 where the length allows, a generic
   butterfly for an odd prime) [EQ-NUM-FFT-003], [EQ-NUM-FFT-004],
   `"bluestein"` (any length as a convolution with a chirp, with the
   convolution length the cheaper of a power of two and a 5-smooth number
   not below `2 N - 1`) [EQ-NUM-FFT-005], and `"direct"` (the defining sum
   with `math.fsum`) [EQ-NUM-FFT-008]. `"auto"` chooses between the mixed
   radix and the chirp by a work model [EQ-NUM-FFT-009]. A method that is
   named is used or the call raises `ValueError`; it is never replaced by
   another. Padding is of the convolution only: the transform returned is
   always the one of the `N` samples given.
3. **Roots of unity by exact index reduction.** The index is reduced
   modulo the order in integers and then to an octant, so sine and cosine
   are evaluated only on `[0, pi / 4]` and the symmetries of the circle
   hold exactly: `w^(N/4) = -i`, `w^(N/2) = -1`, conjugate pairs are
   conjugate [EQ-NUM-FFT-002]. The square of the chirp index is reduced
   modulo `2 N` in integers.
4. **A real signal of even length runs a complex transform of half the
   length** [EQ-NUM-FFT-006]; the zero and Nyquist bins are returned with a
   zero imaginary part by construction. A real signal of odd length runs
   the full complex transform and keeps half of it. `irfft` refuses a
   spectrum whose zero bin, or Nyquist bin for even `n`, has a non-zero
   imaginary part, and does not drop it.
5. **Finite input gives a finite result or `OverflowError`.** Input whose
   largest magnitude is near the top or the bottom of the range is scaled
   by an exact power of two, transformed and scaled back; a coefficient
   that is not a binary64 number raises `OverflowError`. `inf` and `nan`
   are not returned for finite input [EQ-NUM-FFT-007]. Input inside the
   safe window is not scaled, so its result does not pass through `ldexp`.
6. **Plans.** `plan_fft` and `plan_rfft` return an object that names the
   method, the radices, the convolution length, the backend, the modelled
   work and the size of its tables, and transforms any number of signals of
   its length. `repeats` spreads the one-off cost of a kernel over the
   transforms it will run. The function-style calls keep a cache bounded
   in the number of plans (16) and in table entries (`2^20`); a plan larger
   than the bound is built, used and not kept.
7. **`backend="numpy"` is optional and explicit.** It hands the transform
   to `numpy.fft`, returns tuples, and raises `ImportError` naming the
   extra when NumPy is absent. It is never chosen silently, and it is not
   the reference of the tests.
8. **The selectors of `measurement.signal` keep their meaning.** `dft`,
   `idft` and `rfft` now call the new package, with `"fft"` mapped to the
   radix-2 kernel, `"direct"` to the defining sum and `"auto"` to the
   radix-2 kernel for a power of two and to the defining sum otherwise, as
   before. The messages of the refusals are unchanged, also the two of
   `idft` that name the argument `x` of the forward transform; a test
   pins the wording of each. What changes is
   items 1 to 3 of the Context, and the last digits of the defining sum,
   which is now a `math.fsum` of the products with octant-reduced roots
   where it was a running sum. Letting `"auto"` take the fast kernels for
   every length changes the rounding of every one of those call sites and
   of the tests that pin their values; that is a separate decision and is
   not taken here.

## Consequences

- A transform of any length in `O(N log N)` exists below every package of
  the library; no consumer uses it yet beyond the three wrappers of item 8,
  which keep their old cost for lengths that are not a power of two.
- `dft` and `idft` raise `OverflowError` where they returned `inf` or
  `nan`; `idft` returns the inverse where it is representable. Code that
  relied on a non-finite spectrum as a signal of overflow has to catch the
  exception.
- The results of `dft`, `idft` and `rfft` with the defining sum differ
  from the previous ones in the last digits (compare the last row of the
  table below). No test of the library pinned them more closely than that.
- Limitations of this record, by decision or for lack of evidence:
  - No Rader kernel for prime lengths; a length with a large prime factor
    goes to the chirp when the work model prefers it.
  - No radix 8 and no unrolled butterflies of radix 3 and 5: whether they
    pay in pure Python is a measurement that was not made.
  - A real signal of odd length saves nothing over the complex transform.
  - No multidimensional transform, no discrete cosine or sine transform,
    no nonuniform transform.
  - Error bounds: the tests compare every coefficient with an exact
    reference against a budget stated in the test module. The budget of the
    fast kernels, `(4 u (ceil(log2 N) + 3))^2 N sum |x_n|^2` for the squared
    error, is a threshold chosen for the tests, not a theorem proved here or
    taken from a source that was read.
  - `math.fsum` is documented as accurate under IEEE-754 round-half-even
    arithmetic, with a last-bit caveat on builds that add in extended
    precision. The direct kernel claims no more than that.
- Performance: **not measured**. The machine carried other load while this
  was written, so no timing is recorded. The units of the work model were
  fitted to timings taken under that load; they order the kernels and are
  not times. On 30 lengths the model chose the kernel that was faster in
  those timings for 28, and the two misses were within a factor 1.17.
- External libraries: FFTW, FINUFFT and SciPy's transform module were not
  used and are not dependencies. NumPy is compared against in the tests
  when it is installed.
- Nothing here is claimed to be new. The algorithms are those of the
  references below; the literature review says which were read.

## Verification

"Before" is the tree preceding this record. The calls were run against both
trees by one script.

| Check | Before | After |
|---|---|---|
| `dft([1e308] * 4)` | `((inf+nanj), 0j, (nan+nanj), 0j)` | `OverflowError` |
| `dft([max, max])` | `((inf+0j), 0j)` | `OverflowError` |
| `dft([v, -v, v, -v])`, `v = max / 4` | `(0, 0, max, 0)` | the same |
| `idft([max, max])` | `((inf+nanj), 0j)` | `(max, 0)` |
| `idft([max] * 3)`, first value | `inf+nanj` | `max` |
| `rfft` of six samples, last bin | `3.25 - 1.5e-16j` | `3.25 + 0j` |
| `rfft` of eight samples, imaginary part of the last bin | `0.0` | `0.0` |
| `dft([5e-324] * 4)[0]` | `2e-323` | `2e-323` |
| `dft([1, 2, 3], method="fft")` | `ValueError`, "the radix-2 FFT needs a power-of-two length" | the same |
| `dft([1, 2, 3], method="x")` | `ValueError`, "method must be 'auto', 'direct' or 'fft'" | the same |
| `dft([])`, `dft([1.0, nan])` | `ValueError`, "x must be non-empty", "x must be finite" | the same |
| `dft` of four samples (radix 2) | `(4.25, -2.5+1.25j, 2.75, -2.5-1.25j)` | the same |
| `dft` of three samples, bin 1, real part | `-0.8750000000000013` | `-0.8749999999999998` (exact: `-0.875`) |
| `tests/test_assurance_fourier_scale.py`, the 9 tests written before the change | 4 failed | all passed |
| `idft([])`, `idft([nan])` | `ValueError`, "x must be non-empty", "x must be finite" | the same |

The reference of the tests (`tests/fourier_reference.py`) imports nothing
from the package. It takes inputs that are dyadic rationals, computes the
roots of unity in 256-bit fixed point from a Machin formula for `pi` and a
Taylor series, forms the sums in integers and compares each coefficient with
a budget. It is checked on its own first: its roots at the quarter turns
are `1`, `-i`, `-1`, `i`, lie on the circle, sum to zero, are conjugate
symmetric and multiply as powers, its sum for `N = 2` is exact, and its
roots agree with mpmath where that is installed.

- Lengths 1, 2, 3, 4, 5, 7, 16, 31, 32, 63, 64, 127, 128, 255 and 256: every
  coefficient of the forward and the inverse transform, for every kernel
  that accepts the length and ten input classes (random complex, random
  real, constant, an impulse at the start, inside and at the end,
  alternating, twenty-four decades of magnitude, a sinusoid on a bin,
  mixed frequencies), against the exact reference. Every length from 1 to
  60 with random complex input, every kernel and the direct sum.
- 997, 1000, 1024, 1025: every forward coefficient of `fft` and `rfft`;
  inverses and forced methods at 48 chosen bins (every bin in the slow
  tier). 4093, 4096, 16384, 16385, 65536 and 100000: chosen bins against
  the exact reference, closed forms (impulse at every bin; constant,
  sinusoid and mixed frequencies up to 16385 in the default tier, all in
  the slow tier), and every bin against NumPy where it is installed.
- Planner: the method and the radices of each required length are asserted
  (997 and 4093 take the chirp; `1000 = 4 * 2 * 5^3`,
  `100000 = 4 * 4 * 2 * 5^5`).
- Refusals: empty and non-finite input, an unknown method, norm, backend or
  accuracy, a method the length does not allow, a spectrum of the wrong
  length for `irfft`, an imaginary mean or Nyquist bin, a missing NumPy.
- Mutants: 35 registered in `tools/mutation_check.py` (`adr0510_*`), for
  the sign and the reduction of the roots, the index of the direct sum and
  its summation, the rotation of the radix-4 butterfly, the mirror output
  and the row index of the odd butterfly, the stage twiddle, the chirp
  (conjugation, negative lags, convolution length, inverse, scale), the
  real transform (Nyquist bin, odd part, inverse), the norm, the refusals
  of `irfft`, overflow returned as `inf`, scaling, the plan (`repeats`,
  cache eviction, oversized plans) and the selectors and refusals of
  `measurement.signal`. All 35 are killed. Two of them, written first with
  the built-in `sum` in place of `math.fsum`, survived on Python 3.12: the
  built-in sum of floats is compensated since that version and returned the
  same values. They were rewritten as a running sum, and an assertion on a
  bin other than zero was added. A first version of the wrapper of `idft`
  named `spectrum` in two refusals; a test of the exact wording was
  written, failed on it, and the wording was restored.
- Formal verification: none for this record.

## References

- [EQ-MEAS-SIG-001] for the convention; [EQ-NUM-FFT-001] to
  [EQ-NUM-FFT-009] for the scale conventions, the roots, the mixed-radix
  stages, the butterflies, the chirp, the real transform, the scaling, the
  direct sum and the work model.
- [REF-COOLEY-TUKEY-1965], [REF-SINGLETON-1969], [REF-TEMPERTON-1983] for
  the factored transform; [REF-BLUESTEIN-1970] and
  [REF-RABINER-SCHAFER-RADER-1969] for the chirp; [REF-FRIGO-JOHNSON-2005]
  for plans; [REF-SCHATZMAN-1996] for the accuracy of the roots;
  [REF-POCKETFFT] and [REF-NUMPY-FFT] for the conventions compared with;
  [REF-HIGHAM-2002] and [REF-PYTHON-MATH] for summation.
- `docs/research/fourier-literature-review.md` states for each source
  whether it was read, verified bibliographically only, or is an unverified
  secondary statement.
- ADR-0481 for the severity scale and the rules of a finding.
